"""Regression checks for forced actions, replay and whole-batch reservations."""

import asyncio
import io
import json
import math
from types import SimpleNamespace

import pytest

from scottyrl.train.counterfactual import DecisionReplay, compare
from scottyrl.types import Task, ToolCall


@pytest.mark.parametrize('p', [0, .02, .7, 1])
def test_exact_root_credit(p):
    result = compare([.4, 1., -.2, .6], p)
    a, b = result.advantages
    assert (1-p)*a + p*b == pytest.approx(0.)
    assert result.gain == pytest.approx((1-p)*.7)
    assert compare([.8, .1], p).gain == pytest.approx(.7*p)
    x, y = result.weights()
    assert x == -y
    if p in (0, 1):
        assert y == 0
    else:
        logit = math.log(p / (1-p))
        def value(z):
            return .1 + .7 / (1 + math.exp(-z))
        derivative = (value(logit + 1e-5) - value(logit - 1e-5)) / 2e-5
        assert ((1-p)*y - p*x)/2 == pytest.approx(derivative)
    assert compare([1, 1], p).weights() == (0., 0.)
    with pytest.raises(ValueError):
        compare([1, 0, 1], p)


def test_replay_coverage_cost_floor_and_ties():
    tasks = [Task('test', str(i), 4, {'status': status})
             for i, status in enumerate(('empty', 'empty', 'occluded', 'ready'))]
    replay = DecisionReplay(tasks, 4, 2, adaptive=True)
    uniform = DecisionReplay(tasks, 4, 2, adaptive=False)
    assert replay.draw(4) == uniform.draw(4)
    keys = list(replay.history)
    for key in keys:
        replay.record_branch(key, compare([1, 1], .5), 1)
    assert replay.probabilities(keys) == [1/3]*3
    with pytest.raises(ValueError):
        replay.record_branch('0', compare([1, 0], .5), 0)
    replay.record_branch('0', compare([1, 0], .9), 1)
    replay.record_branch('1', compare([1, 0], .9), 2)
    high, medium, low = replay.probabilities(keys)
    assert high > medium > low == pytest.approx(.2/3)
    for _ in range(30):
        assert [t.id == '3' for t in replay.draw(2)] == [t.id == '3' for t in uniform.draw(2)]


def test_anchors_keep_history_sensor_flags_and_call_budget():
    pytest.importorskip('mujoco')
    from scripts.branch_tabletop import LocalPolicy, anchors, branch_batch
    from scripts.tabletop_qwen import Cost

    async def run():
        bank, prefix = await anchors(12)
        assert prefix.calls == 20
        keys = ['tabletop.24.pair_vibration', 'tabletop.24.pair_reflection']
        left, right = [bank[k] for k in keys]
        assert left.observation == right.observation
        assert left.initial != right.initial
        assert left.env.agent_task.info == {}
        original = left.env.world.snapshot()
        cost = Cost()
        rows, prompts, _ = await branch_batch(LocalPolicy(), bank, keys, 1, cost, True)
        assert prompts == [['next:table_shake'], ['next:bright_light']]
        assert left.env.world.snapshot() == original
        assert [r['reward'] for r in rows] == [0, 1, 0, 1, 1, 0, 1, 0]
        assert all(len(r['prefix']) == 2 and len(r['turns']) <= 3 for r in rows)
        assert cost.ticks == sum(r['ticks'] for r in rows)
        assert cost.calls == sum(len(r['turns']) for r in rows)
        assert all(not r['turns'][0]['sample'] for r in rows)
        assert rows == (await branch_batch(LocalPolicy(), bank, keys, 1, Cost(), True))[0]
        point = bank['tabletop.24.occluded.rescan']
        child = point.env.fork()
        assert child.physics_steps == 40
        assert 'located' in (await child.step(ToolCall('locate', ()))).text
        assert point.env.physics_steps == 40
        await child.step(None)
        assert (await child.step(None)).done
        with pytest.raises(RuntimeError):
            child.fork()
    asyncio.run(run())


def test_reservations_cover_all_branches_and_prefix():
    pytest.importorskip('mujoco')
    from scripts.branch_tabletop import LocalPolicy, anchors, train_branches
    async def run():
        _, cost = await anchors(17)
        limits = dict(ticks=cost.ticks + 6400, calls=cost.calls + 32, tokens=32768)
        cfg = SimpleNamespace(seed=17, scenes=1, steps=5, branch='value', explore_temperature=None,
                              tick_penalty=.05, **limits)
        log = io.StringIO()
        report = await train_branches(cfg, LocalPolicy(), None, log)
        train = [r for r in map(json.loads, log.getvalue().splitlines()) if r['phase'] == 'train']
        assert len(train) == 8 and len(report['steps']) == 1
        assert report['cost']['ticks'] == cost.ticks + sum(r['ticks'] for r in train)
        assert report['cost']['calls'] == cost.calls + sum(len(r['turns']) for r in train)
        assert report['cost']['prompt'] == 2 + sum(len(t['prompt_ids']) for r in train for t in r['turns'])
        assert {k.split('.')[1] for k in report['test']}.isdisjoint(k.split('.')[1] for k in report['pool'])
        for k, limit in limits.items():
            setattr(cfg, k, limit - 1)
            with pytest.raises(ValueError, match='Budget'):
                await train_branches(cfg, LocalPolicy(), None, io.StringIO())
            setattr(cfg, k, limit)
    asyncio.run(run())
