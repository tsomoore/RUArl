"""Interface and shape checks for the public training primitives.

These tests verify signatures, return types, and basic shapes. They confirm
the components are pluggable; project behavior is covered by the tabletop and
counterfactual tests.
"""

import asyncio
import inspect

from scottyrl.advantages import compute_group_advantages
from scottyrl.datagen import (
    extension_suffix,
    stitch_trajectory,
    trajectory_to_training_sequences,
)
from scottyrl.envs.base import Env
from scottyrl.policy import MockPolicy
from scottyrl.tinker_adapter import TinkerSession
from scottyrl.train.async_grpo import AsyncGRPOTrainer
from scottyrl.train.common import collect_group, groups_to_batch
from scottyrl.train.sync import SyncTrainer
from scottyrl.types import LLMCall, Observation, Task, TokenSequence, Trajectory

REQUIRED_BATCH_STATS = {
    "num_groups",
    "num_degenerate_groups",
    "frac_degenerate_groups",
    "mean_reward",
    "num_sequences",
    "num_action_tokens",
}


def make_traj(reward=1.0):
    task = Task(goal="g", id="t", max_steps=4)
    return Trajectory(
        task=task,
        calls=[LLMCall([1, 2], [3, 4], [-0.1, -0.2])],
        reward=reward,
        num_steps=1,
    )


def test_advantages_shape():
    out = compute_group_advantages([1.0, 0.0], method="grpo")
    assert out is None or (isinstance(out, list) and len(out) == 2)
    out = compute_group_advantages([1.0], method="reinforce")
    assert isinstance(out, list) and len(out) == 1


def test_datagen_shapes():
    out = extension_suffix([1, 2], [1, 2, 3])
    assert out is None or isinstance(out, list)
    seqs = stitch_trajectory(make_traj())
    assert isinstance(seqs, list) and all(isinstance(s, TokenSequence) for s in seqs)
    # TokenSequence.__post_init__ enforces internal length consistency.
    seqs = trajectory_to_training_sequences(make_traj(), advantage=0.5)
    assert isinstance(seqs, list) and all(isinstance(s, TokenSequence) for s in seqs)


class EchoEnv(Env):
    @property
    def tool_docs(self) -> str:
        return "echo(value): return the value."

    async def initial_observation(self) -> str:
        return "ready"

    async def apply(self, call) -> Observation:
        return Observation(text=f"echo:{call.args[0]}", reward=1.0, done=True)


def test_collect_group_shape():
    task = Task(goal="echo", id="echo.0", max_steps=4)
    policy = MockPolicy(['<tool>echo("hello")</tool>'])
    trajs = asyncio.run(
        collect_group(policy, task, lambda t: EchoEnv(t), group_size=3)
    )
    assert isinstance(trajs, list) and len(trajs) == 3
    assert all(isinstance(t, Trajectory) for t in trajs)


def test_groups_to_batch_shape():
    seqs, stats = groups_to_batch([[make_traj(1.0), make_traj(0.0)]], method="grpo")
    assert isinstance(seqs, list) and isinstance(stats, dict)
    assert REQUIRED_BATCH_STATS <= set(stats)


def test_public_signatures_unchanged():
    """Entry points used by the scripts keep these signatures."""
    assert list(inspect.signature(compute_group_advantages).parameters) == [
        "rewards",
        "method",
    ]
    assert list(inspect.signature(extension_suffix).parameters) == [
        "accumulated",
        "prompt_tokens",
    ]
    assert list(inspect.signature(groups_to_batch).parameters) == ["groups", "method"]
    assert list(inspect.signature(collect_group).parameters) == [
        "policy",
        "task",
        "env_factory",
        "group_size",
        "agent_cls",
    ]
    assert list(inspect.signature(TinkerSession.submit_update).parameters) == [
        "self",
        "datums",
        "loss_fn",
        "lr",
        "grad_clip_norm",
    ]
    assert list(inspect.signature(SyncTrainer.collect_batch).parameters) == ["self", "policy"]
    assert list(inspect.signature(SyncTrainer.build_batch).parameters) == ["self", "groups"]
    assert list(inspect.signature(SyncTrainer.update).parameters) == ["self", "seqs"]
    assert list(inspect.signature(SyncTrainer.evaluate_now).parameters) == ["self", "policy"]
    assert list(inspect.signature(SyncTrainer.train).parameters) == ["self"]


def test_async_trainer_signatures():
    """The async workflow exposes small member exercises with stable inputs."""
    assert list(inspect.signature(AsyncGRPOTrainer).parameters) == [
        "session",
        "env_factory",
        "train_tasks",
        "val_tasks",
        "model_cfg",
        "train_cfg",
        "logger",
    ]
    assert list(inspect.signature(AsyncGRPOTrainer.generate_group).parameters) == [
        "self",
        "task_id",
        "policy",
        "version",
    ]
    assert list(inspect.signature(AsyncGRPOTrainer.rollout_worker).parameters) == [
        "self",
        "results",
        "task_iter",
    ]
    assert list(inspect.signature(AsyncGRPOTrainer.collect_fresh_batch).parameters) == [
        "self",
        "results",
        "stats",
    ]
    assert list(inspect.signature(AsyncGRPOTrainer.update).parameters) == [
        "self",
        "batch",
    ]
    assert list(inspect.signature(AsyncGRPOTrainer.evaluate_now).parameters) == [
        "self",
        "policy",
    ]
    assert list(inspect.signature(AsyncGRPOTrainer.train).parameters) == ["self"]
