"""Boundary and gradient checks for the history/retention factorial experiment."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from scripts.preserve import CueMemory, KL_WEIGHT, Retention, normal_prompts, retention_loss


def reading(status):
    return json.dumps({'block': [-100, 10], 'target': [120, 0], 'holding': False, 'status': status})


def test_memory_is_public_conditional_and_round_trips():
    m = CueMemory()
    root = dict(initial=reading('cue-a'), turns=[], condition='hidden')
    assert not hasattr(m.tag([1], root), 'cue')
    row = dict(root, turns=[{'observation': reading('next')}])
    a = m.tag([1], row)
    b = m.tag([1], dict(row, initial=reading('cue-b')))
    assert a.cue == m.tag([1], dict(row, condition='other')).cue != b.cue
    assert not hasattr(m.tag([1], dict(row, turns=[{'observation': reading('empty')}])), 'cue')
    m.observe([dict(prompt_ids=a, q=[.1, .9]), dict(prompt_ids=b, q=[.9, .1]),
               dict(prompt_ids=[1], q=[0., 1.])])
    saved = json.loads(json.dumps(m.state()))
    assert set(saved) == {'cue-a', 'cue-b'}
    restored = CueMemory(saved)
    assert restored.evidence['cue-a'].prior()[1] > .99
    assert restored.evidence['cue-b'].prior()[1] < .01
    assert restored.state() == saved


def test_mixture_gradient_matches_intervention_objective():
    torch = pytest.importorskip('torch')
    m = CueMemory()
    ids = [m.tag([1], dict(initial=reading(k), turns=[{'observation': reading('next')}]))
           for k in ('cue-a', 'cue-b', 'unseen')]
    logits = torch.tensor([[.3, -.6]] * 3, requires_grad=True, dtype=torch.float64)
    assert m.mix(ids, logits) is logits
    m.observe([dict(prompt_ids=ids[0], q=[0., 1.]), dict(prompt_ids=ids[1], q=[1., 0.])])
    p = m.mix(ids, logits).softmax(-1)[:, 1]
    raw = logits.detach().softmax(-1)[0, 1].item()
    assert p[0] > p[2] > p[1]
    assert p[2].item() == pytest.approx(raw)
    p.sum().backward()
    assert logits.grad[:, 1].tolist() == pytest.approx([raw*(1-raw)*w for w in (.5, .5, 1.)])


def test_frozen_reference_temperature_direction_and_rotation():
    torch = pytest.importorskip('torch')
    theta = torch.tensor([[3., 0.], [1., 2.], [2., 3.]], requires_grad=True)
    engine = SimpleNamespace(temperature=1.5)
    engine.tactic_logits = lambda ids: theta[[x[0] for x in ids]] / engine.temperature
    cache = Retention(engine, [[0], [1], [2]])
    ref = cache.reference.clone()
    assert not ref.requires_grad
    engine.temperature = 6.
    loss, info = cache.batch(1, 2)
    assert loss().item() == pytest.approx(0., abs=1e-7)
    with torch.no_grad():
        theta[0, 1] += 2
    loss().backward()
    assert info['indices'] == [0, 1] and info['kl'] > 0
    assert cache.batch(2, 2)[1]['indices'] == [2, 0]
    assert torch.equal(ref, cache.reference)
    expected = (theta.detach()[:2].div(1.5).softmax(-1) - ref[:2].exp()) * KL_WEIGHT / 3
    torch.testing.assert_close(theta.grad[:2], expected)
    assert theta.grad[0, 1] > 0 and theta.grad[2].abs().sum() == 0
    assert retention_loss(theta, ref).isfinite()


def test_pre_prefix_anchors_and_budget():
    pytest.importorskip('mujoco')
    from scripts.branch_tabletop import LocalPolicy, anchors, train_branches
    from scripts.tabletop_qwen import CONTEXT
    import io

    async def run():
        bank, cost = await anchors(32)
        policy = LocalPolicy()
        normal = normal_prompts(policy, bank)
        assert sorted(x[0] for x in normal) == sorted(['ready']*4 + ['table_shake', 'bright_light']*2)
        limits = dict(ticks=cost.ticks + 6400, calls=cost.calls + 32, tokens=32*CONTEXT + 8*2 + 2*2 - 1)
        args = SimpleNamespace(seed=32, preserve='joint', branch='value', **limits)
        with pytest.raises(ValueError, match='Budget'):
            await train_branches(args, policy, None, io.StringIO())
        assert cost.prompt == cost.sampled == 0
    asyncio.run(run())
