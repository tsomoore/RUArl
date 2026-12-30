"""Targeted unit tests for TabletopPolicy state routing and policy gradients."""

from __future__ import annotations

import asyncio
import json
import math

import pytest

from scottyrl.agents.xml_tool_call import parse_tool_call
from scottyrl.policy import Policy
from scottyrl.tabletop_policy import TabletopPolicy
from scottyrl.types import LLMCall, Task, Trajectory


def _obs_line(
    *,
    block: tuple[int, int] = (120, -40),
    target: tuple[int, int] = (200, 80),
    holding: bool = False,
    status: str = "empty",
) -> str:
    return json.dumps(
        {"block": list(block), "target": list(target), "holding": holding, "status": status},
        separators=(",", ":"),
    )


def _make_prompt(policy: TabletopPolicy, obs_texts: list[str]) -> list[int]:
    messages = [{"role": "system", "content": "Use <tool>...</tool>."}]
    for i, obs_text in enumerate(obs_texts):
        if i > 0:
            messages.append({"role": "assistant", "content": "<tool>locate()</tool>"})
        messages.append({"role": "user", "content": obs_text})
    return policy.encode(policy.render(messages))


def _make_call(
    policy: TabletopPolicy,
    obs_text: str,
    action_text: str,
) -> LLMCall:
    prompt_tokens = _make_prompt(policy, [obs_text])
    completion_tokens = policy.encode(action_text)
    return LLMCall(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        completion_logprobs=[0.0] * len(completion_tokens),
    )


def _make_traj(
    calls: list[LLMCall],
    reward: float,
    turns: list[tuple[int, float]] | None = None,
) -> Trajectory:
    task = Task(goal="move block", id="t0", max_steps=4)
    return Trajectory(
        task=task,
        calls=calls,
        reward=reward,
        num_steps=len(calls),
        turns=list(turns) if turns is not None else [],
    )


def test_protocol_and_validation() -> None:
    policy = TabletopPolicy("learned", seed=0)
    assert isinstance(policy, Policy)
    assert policy.locate_prob("empty") == pytest.approx(0.5)

    with pytest.raises(ValueError):
        TabletopPolicy("invalid")

    bad_prompt = policy.encode(policy.render([{"role": "user", "content": "no json here"}]))
    with pytest.raises(ValueError):
        asyncio.run(policy.complete(bad_prompt))


def test_render_sequence_extension() -> None:
    policy = TabletopPolicy("observe")
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": _obs_line()}]
    p0 = policy.render(msgs)
    completion = asyncio.run(policy.complete(policy.encode(p0)))
    msgs.append({"role": "assistant", "content": completion.text})
    msgs.append({"role": "user", "content": _obs_line(status="located")})
    p1 = policy.render(msgs)
    assert p1.startswith(p0 + completion.text)


@pytest.mark.parametrize("mode", ["retry", "observe", "learned"])
def test_deterministic_holding_and_located_states(mode: str) -> None:
    policy = TabletopPolicy(mode, seed=7)

    holding_prompt = _make_prompt(
        policy,
        [f"holding now\n{_obs_line(block=(10, 20), target=(30, -40), holding=True, status='located')}"],
    )
    holding_comp = asyncio.run(policy.complete(holding_prompt))
    tc = parse_tool_call(holding_comp.text)
    assert tc is not None and tc.name == "place" and tc.args == (30, -40)
    assert sum(holding_comp.logprobs) == 0.0

    located_prompt = _make_prompt(
        policy,
        [
            f"stale\n{_obs_line(block=(1, 2), holding=False, status='empty')}",
            f"fresh\n{_obs_line(block=(55, -12), holding=False, status='located')}",
        ],
    )
    located_comp = asyncio.run(policy.complete(located_prompt))
    tc = parse_tool_call(located_comp.text)
    assert tc is not None and tc.name == "pick" and tc.args == (55, -12)
    assert sum(located_comp.logprobs) == 0.0


def test_retry_observe_and_seeded_learned_modes() -> None:
    obs = f"status\n{_obs_line(block=(15, 25), holding=False, status='empty')}"
    retry = TabletopPolicy("retry")
    observe = TabletopPolicy("observe")
    prompt = _make_prompt(retry, [obs])

    c_retry = asyncio.run(retry.complete(prompt))
    assert c_retry.text == "<tool>pick(15, 25)</tool>"
    assert sum(c_retry.logprobs) == 0.0

    c_observe = asyncio.run(observe.complete(prompt))
    assert c_observe.text == "<tool>locate()</tool>"
    assert sum(c_observe.logprobs) == 0.0

    p1 = TabletopPolicy("learned", seed=42)
    p2 = TabletopPolicy("learned", seed=42)
    actions1 = [asyncio.run(p1.complete(prompt)).text for _ in range(30)]
    actions2 = [asyncio.run(p2.complete(prompt)).text for _ in range(30)]
    assert actions1 == actions2
    assert "<tool>locate()</tool>" in actions1
    assert "<tool>pick(15, 25)</tool>" in actions1

    comp = asyncio.run(p1.complete(prompt))
    assert sum(comp.logprobs) == pytest.approx(math.log(0.5))


def test_concurrent_calls_have_no_shared_episode_state() -> None:
    policy = TabletopPolicy("learned", seed=0)
    prompts = [
        _make_prompt(policy, [_obs_line(block=(1, 2), target=(9, 8), holding=True, status="holding")]),
        _make_prompt(policy, [_obs_line(block=(3, 4), target=(9, 8), holding=False, status="located")]),
        _make_prompt(policy, [_obs_line(block=(5, 6), target=(9, 8), holding=False, status="empty")]),
    ]

    async def run() -> list[str]:
        comps = await asyncio.gather(*(policy.complete(p) for p in prompts))
        return [c.text for c in comps]

    out = asyncio.run(run())
    assert out[0] == "<tool>place(9, 8)</tool>"
    assert out[1] == "<tool>pick(3, 4)</tool>"
    assert out[2] in {"<tool>locate()</tool>", "<tool>pick(5, 6)</tool>"}


def test_update_gradient_direction_and_per_status_independence() -> None:
    # Train using a fresh policy instance that never called complete().
    policy = TabletopPolicy("learned", seed=0)
    empty_obs = _obs_line(block=(10, 10), holding=False, status="empty")
    ready_obs = _obs_line(block=(10, 10), holding=False, status="ready")
    holding_obs = _obs_line(block=(10, 10), target=(20, 20), holding=True, status="holding")
    located_obs = _obs_line(block=(10, 10), holding=False, status="located")

    # Single exact REINFORCE step: locate (A=+0.5) vs pick (A=-0.5) at z=0 -> mean grad = +0.25.
    good = _make_traj(
        [
            _make_call(policy, empty_obs, "<tool>locate()</tool>"),
            _make_call(policy, located_obs, "<tool>pick(10, 10)</tool>"),
            _make_call(policy, holding_obs, "<tool>place(20, 20)</tool>"),
        ],
        reward=1.0,
    )
    bad = _make_traj(
        [
            _make_call(policy, empty_obs, "<tool>pick(10, 10)</tool>"),
        ],
        reward=0.0,
    )
    policy.update([[good, bad]], turn_credit=False)
    assert policy.logits["empty"] == pytest.approx(policy.lr * 0.25)
    assert policy.locate_prob("empty") > 0.5
    assert policy.locate_prob("ready") == pytest.approx(0.5)

    # Opposite preference on "ready": pick beats locate.
    ready_pick = _make_traj([_make_call(policy, ready_obs, "<tool>pick(10, 10)</tool>")], reward=1.0)
    ready_loc = _make_traj([_make_call(policy, ready_obs, "<tool>locate()</tool>")], reward=0.0)
    policy.update([[ready_pick, ready_loc]], turn_credit=False)
    assert policy.logits["ready"] == pytest.approx(-policy.lr * 0.25)
    assert policy.locate_prob("ready") < 0.5

    # Repeat updates converge quickly.
    for _ in range(10):
        policy.update([[good, bad]], turn_credit=False)
    assert policy.locate_prob("empty") > 0.9


def test_update_skips_degenerate_groups_and_non_learned_modes() -> None:
    policy = TabletopPolicy("learned", seed=0)
    obs = _obs_line(status="empty")
    t1 = _make_traj([_make_call(policy, obs, "<tool>locate()</tool>")], reward=1.0)
    t2 = _make_traj([_make_call(policy, obs, "<tool>pick(120, -40)</tool>")], reward=1.0)
    policy.update([[t1, t2]], turn_credit=False)
    assert policy.logits == {}

    for fixed_mode, expected in (("retry", 0.0), ("observe", 1.0)):
        fixed = TabletopPolicy(fixed_mode)
        fixed.update([[t1, _make_traj([_make_call(fixed, obs, "<tool>pick(120, -40)</tool>")], reward=0.0)]])
        assert fixed.locate_prob("empty") == expected
        assert fixed.logits == {}


def test_fork_snapshot_isolation_and_update_from_forked_calls() -> None:
    parent = TabletopPolicy("learned", seed=0)
    parent.logits["empty"] = 0.8

    f1 = parent.fork(seed=123)
    f2 = parent.fork(seed=123)
    assert f1.logits == {"empty": 0.8}
    assert f1.observation_probs == {"empty": pytest.approx(parent.locate_prob("empty"))}

    prompt = _make_prompt(parent, [_obs_line(block=(15, 25), status="empty")])
    seq1 = [asyncio.run(f1.complete(prompt)).text for _ in range(20)]
    seq2 = [asyncio.run(f2.complete(prompt)).text for _ in range(20)]
    assert seq1 == seq2

    # Forked snapshots are isolated from subsequent parent updates and vice versa.
    f1.logits["empty"] = -2.0
    assert parent.logits["empty"] == pytest.approx(0.8)

    # Parent updates from calls generated by forked snapshots using current parent logits.
    good = _make_traj(
        [_make_call(f2, _obs_line(status="empty"), "<tool>locate()</tool>")],
        reward=1.0,
    )
    bad = _make_traj(
        [_make_call(f2, _obs_line(status="empty"), "<tool>pick(120, -40)</tool>")],
        reward=0.0,
    )
    prev_prob = parent.locate_prob("empty")
    parent.update([[good, bad]], turn_credit=False)
    assert parent.locate_prob("empty") > prev_prob
    assert parent.observation_probs["empty"] == pytest.approx(parent.locate_prob("empty"))
    assert f2.logits["empty"] == pytest.approx(0.8)


def test_update_uses_compute_turn_advantages() -> None:
    policy = TabletopPolicy("learned", seed=0)
    ready_obs = _obs_line(status="ready")
    located_obs = _obs_line(status="located")
    holding_obs = _obs_line(target=(50, 50), holding=True, status="holding")

    # Tied terminal rewards (both 1.0): only turn-level progress credit distinguishes pick vs locate.
    direct_pick = _make_traj(
        [
            _make_call(policy, ready_obs, "<tool>pick(120, -40)</tool>"),
            _make_call(policy, holding_obs, "<tool>place(50, 50)</tool>"),
        ],
        reward=1.0,
        turns=[(1, 0.5), (2, 0.5)],
    )
    unnecessary_locate = _make_traj(
        [
            _make_call(policy, ready_obs, "<tool>locate()</tool>"),
            _make_call(policy, located_obs, "<tool>pick(120, -40)</tool>"),
            _make_call(policy, holding_obs, "<tool>place(50, 50)</tool>"),
        ],
        reward=1.0,
        turns=[(1, 0.0), (2, 0.5), (3, 0.5)],
    )
    policy.update([[direct_pick, unnecessary_locate]], turn_credit=True)

    # Turn 0 delta: pick=+0.5, locate=0.0 -> mean=0.25 -> adv = +/- 0.25 * 0.25 = +/- 0.0625.
    # At z=0: (-0.0625 * +0.5 + 0.0625 * -0.5) / 2 = -0.03125.
    assert policy.logits["ready"] == pytest.approx(policy.lr * -0.03125)
    assert policy.locate_prob("ready") < 0.5

    # Degenerate turn-credit group (identical rewards and turn deltas) leaves logits unchanged.
    prev = policy.logits["ready"]
    tied_a = _make_traj(
        [_make_call(policy, ready_obs, "<tool>locate()</tool>")],
        reward=1.0,
        turns=[(1, 0.0)],
    )
    tied_b = _make_traj(
        [_make_call(policy, ready_obs, "<tool>pick(120, -40)</tool>")],
        reward=1.0,
        turns=[(1, 0.0)],
    )
    policy.update([[tied_a, tied_b]], turn_credit=True)
    assert policy.logits["ready"] == prev
