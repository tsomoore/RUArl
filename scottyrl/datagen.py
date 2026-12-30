"""Stitch token-space calls without re-encoding sampled text or training on observations."""

from __future__ import annotations

from scottyrl.types import TokenSequence, Trajectory


def extension_suffix(accumulated: list[int], prompt_tokens: list[int]) -> list[int] | None:
    n = len(accumulated)
    if n > len(prompt_tokens) or accumulated != prompt_tokens[:n]:
        return None
    return prompt_tokens[n:]


def stitch_trajectory(traj: Trajectory) -> list[TokenSequence]:
    return trajectory_to_training_sequences(traj, advantage=0.0)


def trajectory_to_training_sequences(traj: Trajectory, advantage: float) -> list[TokenSequence]:
    return stitch_with_credits(traj, [advantage] * len(traj.calls))


def stitch_with_credits(traj: Trajectory, credits: list[float]) -> list[TokenSequence]:
    """Apply one advantage per call, even when a prompt rewrite splits a turn."""
    sequences = []
    tokens, mask, logprobs, advantages = [], [], [], []

    def emit() -> None:
        if any(mask):
            sequences.append(TokenSequence(tokens, mask, logprobs, advantages))

    for call, credit in zip(traj.calls, credits, strict=True):
        suffix = extension_suffix(tokens, call.prompt_tokens)
        if suffix is None:
            emit()
            tokens, mask, logprobs, advantages = [], [], [], []
            suffix = call.prompt_tokens
        tokens.extend(suffix)
        # Slot j describes target tokens[j+1]; token zero has no predecessor.
        context = max(0, len(tokens) - 1 - len(mask))
        mask.extend([0] * context)
        logprobs.extend([0.0] * context)
        advantages.extend([0.0] * context)
        skip = int(not tokens)
        tokens.extend(call.completion_tokens)
        sampled = max(0, len(call.completion_tokens) - skip)
        mask.extend([1] * sampled)
        logprobs.extend(call.completion_logprobs[skip:] if skip else call.completion_logprobs)
        advantages.extend([credit] * sampled)
    emit()
    return sequences
