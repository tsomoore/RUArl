"""Physics-backed checks of the observation boundary and recovery task protocol."""

import asyncio
import json

import pytest

pytest.importorskip("mujoco")

from scottyrl.agents.xml_tool_call import XMLToolCallAgent
from scottyrl.envs import make_env_factory
from scottyrl.envs.tabletop import TabletopEnv, make_scene
from scottyrl.evaluate import evaluate_policy
from scottyrl.rollout import rollout_phase, run_episode
from scottyrl.tabletop_policy import TabletopPolicy
from scottyrl.types import Task, ToolCall


def test_identical_snapshot_independent_branches_and_no_privileged_prompt():
    async def run():
        task = make_scene(17, "shift")
        saved = json.dumps(task.to_dict())
        first, second = TabletopEnv(task), TabletopEnv(Task.from_dict(json.loads(saved)))
        a, b = await asyncio.gather(first.reset(), second.reset())
        assert a == b and first.physics_steps == second.physics_steps == 0
        assert first.agent_task.info == {} and "shift" not in first.agent_task.id
        reading = json.loads(a.text)
        assert set(reading) == {"block", "target", "holding", "status"}
        refreshed = json.loads((await first.step(ToolCall("locate"))).text)
        assert reading["block"] != refreshed["block"]
        pick = ToolCall("pick", tuple(refreshed["block"]))
        assert json.loads((await first.step(pick)).text)["holding"]
        assert first.physics_steps > 0 and second.physics_steps == 0
        assert await second.initial_observation() == b.text
        assert await first.reset() == a and json.dumps(task.to_dict()) == saved

    asyncio.run(run())


def test_budget_bad_coordinates_and_progress_are_not_terminal_reward():
    async def run():
        env = TabletopEnv(make_scene(42, "clean"))
        initial = json.loads((await env.reset()).text)
        for args in ((True, 1), (0, 300), (1.0, 0)):
            obs = await env.step(ToolCall("pick", args))
            assert json.loads(obs.text)["status"] == "invalid" and not obs.done
        assert env.physics_steps == 0
        result = await env.step(ToolCall("pick", tuple(initial["block"])))
        assert env.world.holding and result.done and result.reward == 0
        with pytest.raises(RuntimeError):
            await env.step(ToolCall("locate"))

    asyncio.run(run())


def test_live_disturbance_counts_against_physics_budget():
    async def run():
        env = TabletopEnv(make_scene(105, "live_shift"))
        seen = json.loads((await env.reset()).text)["block"]
        for _ in range(4):
            obs = await env.step(ToolCall("pick", tuple(seen)))
        assert obs.done and not obs.reward and "physics" in obs.text
        assert 600 < env.physics_steps <= 800

    asyncio.run(run())


def test_held_out_slip_recovery_and_matched_control():
    async def run():
        tasks = [make_scene(105, c) for c in ("clean", "slip", "shift", "miss")]
        factory = make_env_factory("tabletop")
        retry = await evaluate_policy(TabletopPolicy("retry"), tasks, factory)
        observe = await evaluate_policy(TabletopPolicy("observe"), tasks, factory)
        assert retry["success_rate/clean"] == retry["success_rate/miss"] == 1
        assert retry["success_rate/slip"] == retry["success_rate/shift"] == 0
        assert observe["success_rate"] == 1 and observe["avg_physics_steps"] > 0
        with rollout_phase("offline"):
            traj = await run_episode(XMLToolCallAgent(TabletopPolicy("observe")), factory(tasks[2]))
        assert traj.reward == 1 and sum(delta for _, delta in traj.turns) == pytest.approx(1)
        assert len(traj.calls) == 3

    asyncio.run(run())
