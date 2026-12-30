"""Outcome and turn-level group baselines (no within-group std normalization)."""

from __future__ import annotations

from typing import Sequence

from scottyrl.types import Trajectory


def compute_group_advantages(
    rewards: Sequence[float], method: str = "grpo"
) -> list[float] | None:
    if method == "reinforce":
        return [float(r) for r in rewards]
    if method != "grpo":
        raise ValueError(f"Unknown advantage method: {method}")
    if len(rewards) < 2:
        raise ValueError("GRPO requires at least two rollouts per group")
    if all(r == rewards[0] for r in rewards):
        return None
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def compute_turn_advantages(group: list[Trajectory]) -> list[list[float]] | None:
    """Add a local progress contrast to terminal GRPO, once per decision.

    At turn t compare only with rollouts still acting at t. The local term
    is bounded by 0.25 for unit progress deltas of the same sign. A lone
    survivor keeps its outcome advantage. This is an auxiliary objective,
    not a change to the success predicate or a policy-invariance claim.
    """
    turn_values = turn_credits([traj.reward for traj in group],
                               [[delta for _, delta in traj.turns] for traj in group])
    result = []
    for traj, values in zip(group, turn_values, strict=True):
        credits: list[float] = []
        for (end, _), advantage in zip(traj.turns, values, strict=True):
            if not len(credits) < end <= len(traj.calls):
                raise ValueError("Invalid turn boundary")
            credits.extend([advantage] * (end - len(credits)))
        if len(credits) != len(traj.calls):
            raise ValueError("Turn credit requires recorded boundaries for every call")
        result.append(credits)
    return result if any(map(any, result)) else None


def turn_credits(rewards: list[float], deltas: list[list[float]]) -> list[list[float]]:
    """Center progress across all active turns, including scripted motion."""
    outcome = compute_group_advantages(rewards) or [0.0] * len(rewards)
    means: list[float] = []
    counts: list[int] = []
    for row in deltas:
        for i, delta in enumerate(row):
            if i == len(means):
                means.append(0.0)
                counts.append(0)
            counts[i] += 1
            # Repeated identical non-binary floats must still center to exact zero.
            means[i] += (delta - means[i]) / counts[i]

    return [[base + 0.25 * (delta - means[i]) for i, delta in enumerate(row)]
            for row, base in zip(deltas, outcome, strict=True)]
