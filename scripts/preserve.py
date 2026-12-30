"""Public-cue action memory and frozen-reference retention for CF-RUA."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from scottyrl.tabletop_policy import _parse_last_obs

ARMS = ('base', 'kl', 'history', 'joint')
PAIRS = (('kl', 'base'), ('history', 'base'), ('joint', 'base'), ('joint', 'kl'), ('joint', 'history'))
KL_WEIGHT = 0.15
MEMORY_TEMPERATURE = 0.1


class CuePrompt(list):
    """Token ids plus a cue derived only from the public observation transcript."""

    def __init__(self, ids, cue: str):
        super().__init__(ids)
        self.cue = cue


@dataclass
class Evidence:
    count: int = 0
    total_gap: float = 0.

    def prior(self) -> tuple[float, float]:
        # A pseudo-observation from the current network keeps unseen cues neutral.
        p = 1 / (1 + math.exp(-self.total_gap / (self.count * MEMORY_TEMPERATURE)))
        return self.count / (1 + self.count), p


class CueMemory:
    """Fit a small nonparametric policy on executed counterfactual comparisons."""

    def __init__(self, state=None):
        self.evidence = {k: Evidence(**v) for k, v in (state or {}).items()}

    def state(self):
        return {k: asdict(v) for k, v in self.evidence.items()}

    @staticmethod
    def tag(ids, row):
        if row['turns'] and _parse_last_obs(row['turns'][-1]['observation']).status == 'next':
            return CuePrompt(ids, _parse_last_obs(row['initial']).status)
        return ids

    def mix(self, ids, logits):
        """Return logits for the same mixture in sampling, root scoring and loss."""
        import torch

        states = [self.evidence.get(getattr(x, 'cue', None)) for x in ids]
        if not any(states):
            return logits
        prior = [s.prior() if s else (0., .5) for s in states]
        alpha, p = logits.new_tensor(prior).split(1, dim=-1)
        memory = torch.cat((1 - p, p), dim=-1)
        return torch.logaddexp(logits.log_softmax(-1) + torch.log1p(-alpha), (alpha * memory).log())

    def observe(self, decisions):
        # Called only after the whole batch has been scored and optimized.
        for root in decisions:
            key = getattr(root['prompt_ids'], 'cue', None)
            if key is not None:
                entry = self.evidence.setdefault(key, Evidence())
                pick, locate = root['q']
                entry.total_gap += locate - pick
                entry.count += 1


def retention_loss(logits, reference):
    """Mean forward KL(reference || current) over two-action distributions."""
    import torch.nn.functional as F

    return F.kl_div(logits.log_softmax(-1), reference.detach(), log_target=True, reduction='batchmean')


def normal_prompts(engine, bank):
    """Recover pre-prefix public starts, not the post-failure branch states."""
    prompts = []
    for key, point in bank.items():
        if _parse_last_obs(point.initial).status not in ('ready', 'table_shake', 'bright_light'):
            continue
        row = point.row(key)
        row['turns'] = []
        prompts.append(engine.prompt(row, point.env.tool_docs))
    return prompts


class Retention:
    """Cache reference log probabilities once, before any LoRA update."""

    def __init__(self, engine, prompts):
        import torch

        self.engine = engine
        self.temperature = engine.temperature
        self.prompts = prompts
        with torch.no_grad():
            self.reference = engine.tactic_logits(prompts).log_softmax(-1).detach()

    def batch(self, step, size):
        start = (step - 1) * size
        indices = [(start + i) % len(self.prompts) for i in range(size)]
        prompts = [self.prompts[i] for i in indices]
        record = {'indices': indices, 'kl': None}

        def loss():
            # Match deployment temperature even during high-temperature exploration.
            logits = self.engine.tactic_logits(prompts) * (self.engine.temperature / self.temperature)
            value = retention_loss(logits, self.reference[indices])
            record['kl'] = value.detach().item()
            return KL_WEIGHT * value

        return loss, record


def paired_probe(engine, bank, prompts):
    """Score matched next observations without action sampling or policy updates."""
    import torch

    with torch.no_grad():
        scores = engine.tactic_logits(prompts).softmax(-1)[:, 1].tolist()
    return [{'initial': p.initial, 'next': p.prefix[-1]['observation'], 'p_locate': prob}
            for p, prob in zip(bank, scores, strict=True)]
