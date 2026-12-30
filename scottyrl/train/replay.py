"""Prioritize failure *starts*, never reuse old actions in a policy update."""

from __future__ import annotations

import random
from dataclasses import dataclass

from scottyrl.types import Task


@dataclass
class _History:
    successes: float = 0.0
    valid: float = 0.0
    ticks: float = 0.0
    groups: float = 0.0


class FailureReplay:
    """Online task sampler. Keep the normal/failure mixture fixed in expectation.

    One shuffled coverage pass precedes weighted sampling. Only failures compete
    for a failure slot. A 20% uniform component keeps both extremes reachable.
    The controller never receives the history or failure classification.
    """

    failure_statuses = frozenset({'empty'})

    def __init__(self, tasks: list[Task], group_size: int, method: str, seed: int,
                 *, adaptive: bool = True):
        self.tasks = {task.id: task for task in tasks}
        if not tasks or len(self.tasks) != len(tasks):
            raise ValueError("Replay requires nonempty tasks with unique ids")
        if group_size < 2 or method not in ("grpo", "turn_grpo"):
            raise ValueError("Replay requires a GRPO group of at least two")
        self.group_size = group_size
        self.method = method
        self.rng = random.Random(seed)
        # Separate draws keep the uniform slot schedule paired across ablations.
        self._priority_rng = random.Random(f"priority:{seed}")
        self.adaptive = adaptive
        self.history = {t.id: _History() for t in tasks if t.info.get('status') in self.failure_statuses}
        if adaptive and not self.history:
            raise ValueError("No failure snapshots in the training split")
        self._coverage = list(self.tasks)
        self.rng.shuffle(self._coverage)

    def record(self, task_id: str, rewards: list[float], ticks: int, valid: bool) -> None:
        h = self.history.get(task_id)
        if h is None:
            return
        if len(rewards) != self.group_size or any(r not in (0, 1) for r in rewards) or ticks < 0:
            raise ValueError("Expected one complete binary-reward group and its simulator cost")
        # Forget old evidence as the policy changes; include all-tie groups.
        h.groups = 0.9 * h.groups + 1
        h.successes = 0.9 * h.successes + sum(rewards)
        h.valid = 0.9 * h.valid + int(valid)
        h.ticks = 0.9 * h.ticks + ticks

    def probabilities(self, candidates: list[str]) -> list[float]:
        """Conditional distribution within the remaining failure pool."""
        weights = []
        for key in candidates:
            h = self.history[key]
            # Beta(1,1) smoothing. For local credit even tied endpoints can
            # produce a gradient, so estimate the observed nonzero-group rate.
            if self.method == "turn_grpo":
                useful = (1 + h.valid) / (2 + h.groups)
            else:
                p = (1 + h.successes) / (2 + self.group_size * h.groups)
                useful = 1 - p**self.group_size - (1 - p)**self.group_size
            # One nominal 400-tick pick/place per rollout as the cost prior.
            cost = (400 * self.group_size + h.ticks) / (1 + h.groups)
            weights.append(useful / cost)
        return self._mix(weights)

    @staticmethod
    def _mix(weights: list[float]) -> list[float]:
        total = sum(weights)
        if not total:
            return [1 / len(weights)] * len(weights)
        return [0.2 / len(weights) + 0.8 * weight / total for weight in weights]

    def draw(self, count: int = 1) -> list[Task]:
        if not 1 <= count <= len(self.tasks):
            raise ValueError("Group count exceeds the available distinct tasks")
        # Keep normal slot positions independent of which failure wins a draw.
        pool = [k for k in self.tasks if k not in self.history] + list(self.history)
        result = []
        for _ in range(count):
            if self._coverage:
                key = self._coverage.pop()
            else:
                key = self.rng.choice(pool)
                if self.adaptive and key in self.history:
                    failures = [k for k in pool if k in self.history]
                    key = self._priority_rng.choices(failures, self.probabilities(failures))[0]
            pool.remove(key)
            result.append(self.tasks[key])
        return result
