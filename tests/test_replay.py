"""The adaptive sampler must not consume evaluation results or stale outcomes."""

import asyncio

import pytest

from scottyrl.config import ModelConfig, TrainConfig
from scottyrl.train.async_grpo import AsyncGRPOTrainer, GroupResult
from scottyrl.train.replay import FailureReplay
from scottyrl.train.sync import SyncTrainer
from scottyrl.types import Task, Trajectory


def tasks():
    return [Task("move", key, 4, {"status": "empty" if key != "clean" else "ready"})
            for key in ("clean", "hard", "medium", "expensive", "easy")]


def test_priority_cost_difficulty_and_exploration_floor():
    sampler = FailureReplay(tasks(), 4, "grpo", 42)
    for _ in range(15):
        sampler.record("hard", [0] * 4, 1600, False)
        sampler.record("medium", [1, 0, 1, 0], 1600, True)
        sampler.record("expensive", [1, 0, 1, 0], 3200, True)
        sampler.record("easy", [1] * 4, 1600, False)
    probs = sampler.probabilities(list(sampler.history))
    hard, medium, expensive, easy = probs
    assert hard == pytest.approx(easy)
    assert medium > expensive > hard >= 0.2 / 4
    assert sum(probs) == pytest.approx(1)
    with pytest.raises(ValueError):
        sampler.record("hard", [0], 400, False)


def test_turn_sampler_uses_progress_even_when_terminal_rewards_tie():
    sampler = FailureReplay(tasks(), 4, "turn_grpo", 7)
    sampler.record("hard", [0] * 4, 1600, True)
    sampler.record("easy", [0] * 4, 1600, False)
    useful, degenerate = sampler.probabilities(["hard", "easy"])
    assert useful > degenerate


def test_coverage_and_normal_start_schedule_match_uniform():
    bank = tasks()
    uniform = FailureReplay(bank, 4, "grpo", 3, adaptive=False)
    adaptive = FailureReplay(bank, 4, "grpo", 3)
    for sampler in (uniform, adaptive):
        assert {t.id for t in sampler.draw(5)} == {t.id for t in bank}
    for _ in range(30):
        u, a = uniform.draw(3), adaptive.draw(3)
        assert len({t.id for t in a}) == 3
        assert [t.id == "clean" for t in a] == [t.id == "clean" for t in u]


def test_trainer_records_only_accepted_groups():
    cfg = TrainConfig(env="tabletop", adaptive_replay=True, group_size=2,
                      groups_per_batch=1, max_staleness=0)
    args = (None, None, tasks(), [], ModelConfig(), cfg, None)
    trainer = AsyncGRPOTrainer(*args)
    queue = asyncio.Queue()
    queue.put_nowait(GroupResult("hard", -1, [], [0, 0], 800))
    queue.put_nowait(GroupResult("easy", 0, [], [1, 1], 800))
    asyncio.run(trainer.collect_fresh_batch(queue, {}))
    hard, easy = trainer.replay.probabilities(["hard", "easy"])
    assert hard > easy
    sync = SyncTrainer(*args)
    sync.build_batch([[Trajectory(tasks()[-1], [], 1, 1, {"physics_steps": 400}) for _ in range(2)]])
    assert sync.replay.probabilities(["hard", "easy"]) == [hard, easy]
