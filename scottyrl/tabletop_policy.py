"""Minimal trainable CPU-only discrete tactic policy for tabletop RL demos."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass

from scottyrl.advantages import compute_group_advantages, compute_turn_advantages
from scottyrl.agents.xml_tool_call import parse_tool_call
from scottyrl.policy import Completion
from scottyrl.types import Trajectory

RULES = {
    "retry": frozenset(),
    "feedback": frozenset({"empty"}),
    "guarded": frozenset({"empty", "occluded", "next", "released"}),
}
VALID_MODES = frozenset({*RULES, "observe", "learned"})
_REQUIRED_OBS_KEYS = frozenset({"block", "target", "holding", "status"})


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _log_sigmoid(x: float) -> float:
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def _parse_xy(value: object) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in value)
    ):
        raise ValueError(f"Expected [x, y] numeric coordinates, got {value!r}")
    return int(value[0]), int(value[1])


@dataclass(frozen=True)
class _ObsState:
    block: tuple[int, int]
    target: tuple[int, int]
    holding: bool
    status: str

    @property
    def is_decision(self) -> bool:
        return not self.holding and self.status != "located"


def _parse_last_obs(prompt_text: str) -> _ObsState:
    """Extract the final compact JSON observation line from a rendered prompt."""
    for raw_line in reversed(prompt_text.splitlines()):
        line = raw_line.strip()
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or not _REQUIRED_OBS_KEYS.issubset(obj):
            continue
        holding = obj["holding"]
        status = obj["status"]
        if not isinstance(holding, bool) or not isinstance(status, str):
            raise ValueError(f"Malformed observation types in {obj!r}")
        return _ObsState(
            block=_parse_xy(obj["block"]),
            target=_parse_xy(obj["target"]),
            holding=holding,
            status=status,
        )
    raise ValueError("No valid observation JSON line found in prompt")


def _format_tool_call(name: str, xy: tuple[int, int] | None = None) -> str:
    if xy is None:
        return f"<tool>{name}()</tool>"
    return f"<tool>{name}({xy[0]}, {xy[1]})</tool>"


class TabletopPolicy:
    """Stateless-per-episode discrete tactic policy over ``locate`` vs ``pick``.

    Modes:
      - ``"retry"``: always pick the last block reading in decision states.
      - ``"observe"``: always re-locate before picking in decision states.
      - ``"feedback"``: re-locate only after an empty grasp.
      - ``"guarded"``: also refresh after occlusion or a subgoal transition.
      - ``"learned"``: sample ``locate`` vs ``pick`` from a Bernoulli policy
        parameterized by a scalar logit per observable ``status`` (initialized
        to 0.0, i.e. probability 0.5).

    Deterministic transitions (all modes):
      - When ``holding`` is True: ``place(target_x, target_y)``.
      - When ``status == "located"``: ``pick(block_x, block_y)``.
    """

    def __init__(self, mode: str, seed: int = 0, lr: float = 1.5) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {mode!r}")
        self.mode = mode
        self.seed = seed
        self.lr = lr
        self.logits: dict[str, float] = {}
        self._rng = random.Random(seed)

    def locate_prob(self, status: str) -> float:
        """Probability of choosing ``locate()`` in observable decision ``status``."""
        if self.mode in RULES:
            return float(status in RULES[self.mode])
        if self.mode == "observe":
            return 1.0
        return _sigmoid(self.logits.get(status, 0.0))

    @property
    def observation_probs(self) -> dict[str, float]:
        """Per-status ``locate()`` probabilities for all updated decision statuses."""
        return {status: self.locate_prob(status) for status in sorted(self.logits)}

    def fork(self, seed: int) -> TabletopPolicy:
        """Return a snapshot with copied logits and its own seeded RNG."""
        snapshot = TabletopPolicy(mode=self.mode, seed=seed, lr=self.lr)
        snapshot.logits = dict(self.logits)
        return snapshot

    def render(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        text = "".join(f"<{m['role']}>\n{m['content']}\n" for m in messages)
        if add_generation_prompt:
            text += "<assistant>\n"
        return text

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    async def complete(self, prompt_tokens: list[int]) -> Completion:
        obs = _parse_last_obs(bytes(prompt_tokens).decode("utf-8"))
        decision_logprob = 0.0

        if obs.holding:
            text = _format_tool_call("place", obs.target)
        elif obs.status == "located":
            text = _format_tool_call("pick", obs.block)
        elif self.mode != "learned":
            text = (_format_tool_call("locate") if self.locate_prob(obs.status)
                    else _format_tool_call("pick", obs.block))
        else:
            logit = self.logits.get(obs.status, 0.0)
            if self._rng.random() < _sigmoid(logit):
                text = _format_tool_call("locate")
                decision_logprob = _log_sigmoid(logit)
            else:
                text = _format_tool_call("pick", obs.block)
                decision_logprob = _log_sigmoid(-logit)

        tokens = self.encode(text)
        logprobs = [0.0] * len(tokens)
        # The common XML prefix is deterministic. Only the first tool byte branches.
        logprobs[len("<tool>")] = decision_logprob
        return Completion(text=text, tokens=tokens, logprobs=logprobs)

    def update(
        self,
        groups: list[list[Trajectory]],
        *,
        turn_credit: bool = False,
    ) -> int:
        """Update from completed calls; return the number of nonzero-credit groups.

        Gradients are computed purely from each completed ``LLMCall``'s rendered
        prompt observation JSON and emitted XML tool call, with no shared
        pending state across episodes.
        """
        if self.mode != "learned":
            return 0

        # Snapshot probabilities before accumulating so all calls are on-policy.
        probs: dict[str, float] = {}
        grads: dict[str, float] = {}
        counts: dict[str, int] = {}
        valid = 0

        for group in groups:
            if turn_credit:
                turn_advs = compute_turn_advantages(group)
                if turn_advs is None:
                    continue
                traj_adv_lists = turn_advs
            else:
                ep_advs = compute_group_advantages([t.reward for t in group], method="grpo")
                if ep_advs is None:
                    continue
                traj_adv_lists = [[adv] * len(t.calls) for t, adv in zip(group, ep_advs)]

            valid += 1
            for traj, call_advs in zip(group, traj_adv_lists, strict=True):
                for call, adv in zip(traj.calls, call_advs, strict=True):
                    obs = _parse_last_obs(bytes(call.prompt_tokens).decode("utf-8"))
                    if not obs.is_decision:
                        continue
                    tool_call = parse_tool_call(bytes(call.completion_tokens).decode("utf-8"))
                    if tool_call is None or tool_call.name not in ("locate", "pick"):
                        continue

                    status = obs.status
                    p = probs.get(status)
                    if p is None:
                        p = _sigmoid(self.logits.get(status, 0.0))
                        probs[status] = p

                    grad_logp = (1.0 - p) if tool_call.name == "locate" else -p
                    grads[status] = grads.get(status, 0.0) + adv * grad_logp
                    counts[status] = counts.get(status, 0) + 1

        for status, total_grad in grads.items():
            self.logits[status] = self.logits.get(status, 0.0) + self.lr * (
                total_grad / counts[status]
            )
        return valid
