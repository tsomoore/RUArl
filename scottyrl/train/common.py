"""Concurrent sampling and group-relative credit for both trainers."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Iterable
from typing import Any, TypeVar

from scottyrl.advantages import compute_group_advantages, compute_turn_advantages
from scottyrl.agents.base import Agent
from scottyrl.agents.xml_tool_call import XMLToolCallAgent
from scottyrl.datagen import stitch_with_credits, trajectory_to_training_sequences
from scottyrl.envs.base import Env
from scottyrl.policy import Policy
from scottyrl.rollout import run_episode
from scottyrl.types import Task, TokenSequence, Trajectory

T = TypeVar("T")


async def gather_rollouts(coros: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """Cancel sibling episodes on error; gather alone leaves them running."""
    tasks = [asyncio.create_task(coro) for coro in coros]
    try:
        return await asyncio.gather(*tasks)
    finally:
        pending = [task for task in tasks if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


async def collect_group(
    policy: Policy,
    task: Task,
    env_factory: Callable[[Task], Env],
    group_size: int,
    agent_cls: type[Agent] = XMLToolCallAgent,
) -> list[Trajectory]:
    async def sample() -> Trajectory:
        return await run_episode(agent_cls(policy), env_factory(task))

    return await gather_rollouts(sample() for _ in range(group_size))


def groups_to_batch(
    groups: list[list[Trajectory]],
    method: str = "grpo",
) -> tuple[list[TokenSequence], dict]:
    sequences = []
    degenerate = count = 0
    total = 0.0
    for group in groups:
        rewards = [traj.reward for traj in group]
        total += sum(rewards)
        count += len(rewards)
        if method == "turn_grpo":
            credits = compute_turn_advantages(group)
            if credits is None:
                degenerate += 1
                continue
            for traj, credit in zip(group, credits):
                sequences.extend(stitch_with_credits(traj, credit))
        else:
            advantages = compute_group_advantages(rewards, method)
            if advantages is None:
                degenerate += 1
                continue
            for traj, advantage in zip(group, advantages):
                sequences.extend(trajectory_to_training_sequences(traj, advantage))
    return sequences, {
        "num_groups": len(groups),
        "num_degenerate_groups": degenerate,
        "frac_degenerate_groups": degenerate / len(groups) if groups else 0.0,
        "mean_reward": total / count if count else 0.0,
        "num_sequences": len(sequences),
        "num_action_tokens": sum(seq.num_action_tokens for seq in sequences),
    }
