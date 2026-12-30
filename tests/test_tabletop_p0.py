"""Paired physical disturbances, competing recovery rules and budget enforcement."""

import asyncio
import json
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("mujoco")

from scottyrl.agents.xml_tool_call import XMLToolCallAgent
from scottyrl.envs.tabletop import FULL_START, TabletopEnv, make_scene
from scottyrl.envs.tabletop_physics import ACTION_STEPS, SENSOR_STEPS, World
from scottyrl.rollout import rollout_phase, run_episode
from scottyrl.tabletop_policy import TabletopPolicy
from scottyrl.types import ToolCall


@pytest.mark.parametrize("condition", FULL_START)
def test_branch_matches_live_failure_and_replay_cost(condition):
    async def run():
        live = TabletopEnv(make_scene(45, FULL_START[condition]))
        branch = TabletopEnv(make_scene(45, condition))
        initial = json.loads((await live.reset()).text)
        missed = await live.step(ToolCall("pick", tuple(initial["block"])))
        assert missed == await branch.reset()
        assert live.world.snapshot() == branch.world.snapshot()
        assert live.physics_steps == branch.task.info["prefix_ticks"]
        assert branch.physics_steps == 0
        refresh = ToolCall("locate")
        assert await live.step(refresh) == await branch.step(refresh)
        assert branch.physics_steps == SENSOR_STEPS
        assert await branch.step(refresh) == await live.step(refresh)

    asyncio.run(run())


def test_two_block_progress_and_terminal_preservation():
    async def run():
        env = TabletopEnv(make_scene(121, "pair_clean"))
        red = json.loads((await env.reset()).text)
        await env.step(ToolCall("pick", tuple(red["block"])))
        first = await env.step(ToolCall("place", tuple(red["target"])))
        assert not first.done and first.reward == 0 and 0.5 < env.progress < 1
        blue = json.loads(first.text)
        assert blue["status"] == "next" and blue["target"] != red["target"]
        fork = World(env.world.snapshot(), pair=True)
        assert fork.active == 1 and fork.xy == env.world.xy
        assert fork.xy == pytest.approx(tuple(blue["block"]), abs=3)
        # A disturbed completed goal must invalidate otherwise correct placement.
        env.world.active = 0
        env.world.push(45, 0)
        env.world.active = 1
        await env.step(ToolCall("pick", tuple(blue["block"])))
        result = await env.step(ToolCall("place", tuple(blue["target"])))
        assert result.reward == 0 and env.progress < 1

    asyncio.run(run())


@pytest.mark.parametrize("condition,modes", [
    ("occluded", {"guarded": 1, "feedback": 0}),
    ("glare", {"guarded": 0, "retry": 1}),
    ("live_shift", {"observe": 0, "feedback": 1}),
    ("pair_shift", {"guarded": 1, "feedback": 0}),
    ("pair_occluded", {"guarded": 1, "retry": 0}),
])
def test_rules_have_distinct_failure_modes(condition, modes):
    async def run():
        task = make_scene(347, condition)
        with rollout_phase("offline"):
            for mode, expected in modes.items():
                agent = XMLToolCallAgent(TabletopPolicy(mode))
                result = await run_episode(agent, TabletopEnv(task))
                assert result.reward == expected and "stop_reason" not in result.info
                assert result.info["physics_steps"] <= task.max_steps * ACTION_STEPS
                assert agent.task.info == {}

    asyncio.run(run())


def test_paired_run_budget_and_reproducibility(tmp_path):
    cli = Path(__file__).resolve().parents[1] / "scripts" / "tabletop.py"
    args = [sys.executable, str(cli), "--scenes", "1", "--runs", "2", "--train-scenes", "1",
            "--budget-ticks", "8200", "--budget-calls", "40"]
    result = json.loads(subprocess.check_output([*args, "--write-splits", str(tmp_path)]))
    assert result == json.loads(subprocess.check_output(args))
    assert len(result["runs"]) == 2
    for run in result["runs"]:
        assert set(run["train_ids"]).isdisjoint(run["test_ids"])
        for method in run["methods"].values():
            if "training" in method:
                train = method["training"]
                assert 0 < train["prefix_ticks"] < train["physics_steps"] <= 8200
                assert train["tool_calls"] <= 40
                assert sum(train["group_counts"].values()) == train["groups"]
    stats = result["summary"]["paired_deltas"]["adaptive_turn - uniform_turn"]["recovery"]
    # With only coverage draws the paired trajectories must be identical.
    assert stats == {"mean": 0.0, "ci95": [0.0, 0.0], "sd": 0.0}
