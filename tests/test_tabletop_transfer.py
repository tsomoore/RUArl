"""Counterfactual sensor histories, long-horizon transfer and budget boundaries."""

import asyncio
import json

import pytest

pytest.importorskip('mujoco')

from scottyrl.envs.tabletop import HISTORY, TRANSFER, TabletopEnv, make_scene
from scottyrl.types import ToolCall


def test_history_requires_opposite_actions_at_identical_blue_observation():
    async def play(condition, scan):
        env = TabletopEnv(make_scene(101, condition))
        red = json.loads((await env.reset()).text)
        await env.step(ToolCall('pick', tuple(red['block'])))
        next_obs = await env.step(ToolCall('place', tuple(red['target'])))
        blue = json.loads(next_obs.text)
        if scan:
            blue = json.loads((await env.step(ToolCall('locate'))).text)
        pick = await env.step(ToolCall('pick', tuple(blue['block'])))
        holding = json.loads(pick.text.splitlines()[0])['holding']
        if holding:
            assert (await env.step(ToolCall('place', tuple(blue['target'])))).reward == 1
        return red['status'], next_obs.text, holding

    shake, bright = HISTORY
    a, b = asyncio.run(play(shake, True)), asyncio.run(play(bright, True))
    assert a[0] != b[0] and a[1] == b[1] and a[2] and not b[2]
    assert not asyncio.run(play(shake, False))[2] and asyncio.run(play(bright, False))[2]


def test_guarded_can_solve_continuous_shift_and_eight_turn_cascade():
    from scottyrl.agents.xml_tool_call import XMLToolCallAgent
    from scottyrl.rollout import rollout_phase, run_episode
    from scottyrl.tabletop_policy import TabletopPolicy

    with rollout_phase('offline'):
        for c, steps in zip(TRANSFER, (3, 8)):
            task = make_scene(208, c)
            agent = XMLToolCallAgent(TabletopPolicy('guarded'))
            traj = asyncio.run(run_episode(agent, TabletopEnv(task)))
            assert traj.reward == 1 and traj.num_steps == steps
            assert 0 < traj.info['physics_steps'] <= task.max_steps * 200
