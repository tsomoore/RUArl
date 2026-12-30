"""Counterfactual action credit and cost-aware replay of training decisions."""

from dataclasses import dataclass
from math import isfinite

from scottyrl.train.replay import FailureReplay


@dataclass(frozen=True)
class Comparison:
    """Detached Monte Carlo estimates under the pre-update continuation policy."""

    pick: float
    locate: float
    probability: float  # P(locate | public history)

    @property
    def gap(self) -> float:
        return self.locate - self.pick

    @property
    def gain(self) -> float:
        # Local headroom, NOT realized improvement after the optimizer step.
        return ((1 - self.probability) * self.gap if self.gap >= 0
                else -self.probability * self.gap)

    @property
    def advantages(self) -> tuple[float, float]:
        return -self.probability * self.gap, (1 - self.probability) * self.gap

    def weights(self) -> tuple[float, float]:
        """Two log-prob coefficients for a loss averaged over both actions.

        The factor of two cancels the per-action mean. The gradient then equals
        grad P(locate) * (Q_locate - Q_pick); suffix tokens receive no credit.
        """
        weight = 2 * self.probability * (1 - self.probability) * self.gap
        return -weight, weight


def compare(utilities: list[float], probability: float) -> Comparison:
    """Inputs are pairs in intervention order: pick, locate, pick, locate, ..."""
    if not utilities or len(utilities) % 2 or not all(map(isfinite, utilities)):
        raise ValueError('Expected complete finite action pairs')
    if not 0 <= probability <= 1:
        raise ValueError('Invalid locate probability')
    n = len(utilities) // 2
    return Comparison(sum(utilities[::2]) / n, sum(utilities[1::2]) / n, probability)


class DecisionReplay(FailureReplay):
    """Allocate failure slots by discounted local improvement per budget share."""

    failure_statuses = frozenset({'empty', 'occluded'})

    def __init__(self, tasks, group_size: int, seed: int, *, adaptive: bool):
        super().__init__(tasks, group_size, 'grpo', seed, adaptive=adaptive)
        self.gains = dict.fromkeys(self.history, 0.)
        self.costs = dict.fromkeys(self.history, 0.)

    def record_branch(self, key: str, comparison: Comparison, cost: float) -> None:
        if not isfinite(cost) or cost <= 0:
            raise ValueError('Expected the actual positive cost of all continuations')
        if key in self.history:
            self.gains[key] = 0.9 * self.gains[key] + comparison.gain
            self.costs[key] = 0.9 * self.costs[key] + cost

    def probabilities(self, candidates: list[str]) -> list[float]:
        # No missing observations after the shuffled coverage pass. A batch
        # straddling its boundary may still contain unseen states: keep it uniform.
        if any(not self.costs[k] for k in candidates):
            return [1 / len(candidates)] * len(candidates)
        return self._mix([self.gains[k] / self.costs[k] for k in candidates])
