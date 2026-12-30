"""Numerical edge cases for group and turn credit."""

import pytest

from scottyrl.advantages import compute_group_advantages, compute_turn_advantages
from scottyrl.datagen import extension_suffix, stitch_trajectory
from scottyrl.train.common import groups_to_batch
from scottyrl.types import LLMCall, Task, Trajectory


def trajectory(reward, deltas):
    calls = [
        LLMCall([1, 2], [3, 4], [-0.2, -0.3]),
        LLMCall([1, 2, 3, 4, 5], [6], [-0.1]),
        LLMCall([1, 7], [8], [-0.4]),  # template rewrote history
    ]
    return Trajectory(Task("place", "case", 3), calls, reward, len(deltas), turns=deltas)


def test_group_centering_not_normalization():
    assert compute_group_advantages([0, 1, 2]) == [-1, 0, 1]
    assert compute_group_advantages([0.1] * 3) is None
    assert compute_group_advantages([0.4], "reinforce") == [0.4]
    with pytest.raises(ValueError):
        compute_group_advantages([1])
    with pytest.raises(ValueError):
        compute_group_advantages([0, 1], "unknown")


def test_turn_credit_survives_stitch_and_rewrite_without_reward_leakage():
    a = trajectory(0, [(1, 0.5), (2, 0.0), (3, -0.5)])
    b = trajectory(0, [(1, 0.0), (2, 0.0), (3, 0.0)])
    assert groups_to_batch([[a, b]])[0] == []
    seqs, stats = groups_to_batch([[a, b]], method="turn_grpo")
    assert stats["mean_reward"] == 0 and stats["num_action_tokens"] == 8
    assert seqs[0].tokens == [1, 2, 3, 4, 5, 6]
    assert seqs[0].mask == [0, 1, 1, 0, 1]
    assert seqs[0].logprobs == [0, -0.2, -0.3, 0, -0.1]
    assert seqs[0].advantages == [0, 0.0625, 0.0625, 0, 0]
    assert seqs[1].tokens == [1, 7, 8]
    assert seqs[1].advantages == [0, -0.0625]
    assert seqs[3].advantages == [0, 0.0625]


def test_identical_fractional_progress_has_no_spurious_gradient():
    same = trajectory(0, [(1, 0.1), (2, 0.65), (3, 0.0)])
    assert compute_turn_advantages([same] * 3) is None


def test_multicall_turn_and_lone_survivor():
    a = trajectory(1, [(2, 0.5), (3, 0.5)])
    b = trajectory(0, [(3, 0.0)])
    assert compute_turn_advantages([a, b]) == [[0.5625, 0.5625, 0.5], [-0.5625] * 3]
    b.turns = [(2, 0.5)]
    with pytest.raises(ValueError, match="boundaries"):
        compute_turn_advantages([a, b])


def test_mixed_degenerate_batch_and_zero_centered_rollout():
    a, b, c = [trajectory(r, []) for r in (0, 0.5, 1)]
    seqs, stats = groups_to_batch([[c, c], [a, b, c]])
    assert stats["mean_reward"] == 0.7
    assert stats["frac_degenerate_groups"] == 0.5
    assert [seq.advantages[-1] for seq in seqs] == [-0.5, -0.5, 0, 0, 0.5, 0.5]


def test_no_target_for_first_token_or_context_only():
    assert extension_suffix([1], [1]) == []
    assert extension_suffix([1, 2], [1]) is None
    traj = trajectory(0, [])
    traj.calls = [LLMCall([], [1], [-0.1]), LLMCall([2, 3], [], [])]
    assert stitch_trajectory(traj) == []
