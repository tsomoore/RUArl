"""Paired CPU ablations for cost-aware recovery replay in headless MuJoCo."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np

from scottyrl.agents.xml_tool_call import XMLToolCallAgent
from scottyrl.envs.tabletop import FULL_START, HELDOUT, RECOVERY, TRAIN, TabletopEnv, make_scene
from scottyrl.envs.tabletop_physics import ACTION_STEPS
from scottyrl.rollout import rollout_phase, run_episode
from scottyrl.tabletop_policy import TabletopPolicy
from scottyrl.train.common import gather_rollouts
from scottyrl.train.replay import FailureReplay
from scottyrl.types import Task, Trajectory, save_tasks

GROUP_SIZE = 4


@dataclass(frozen=True)
class Budget:
    ticks: int = 64000
    calls: int = 480


def scenes(seeds: list[int], conditions: tuple[str, ...]) -> list[Task]:
    return [make_scene(seed, condition) for seed in seeds for condition in conditions]


async def sample(policy: TabletopPolicy, task: Task, seed: int) -> Trajectory:
    # Each episode has its own stream, independent of worker scheduling.
    agent = XMLToolCallAgent(policy.fork(seed))
    traj = await run_episode(agent, TabletopEnv(task))
    if "stop_reason" in traj.info:
        raise RuntimeError(traj.info["stop_reason"])
    return traj


async def fit(tasks: list[Task], seed: int, method: str, adaptive: bool, budget: Budget):
    policy = TabletopPolicy("learned", seed)
    replay = FailureReplay(tasks, GROUP_SIZE, method, seed, adaptive=adaptive)
    decisions = random.Random(f"actions:{seed}")
    # Charge the failed prefix once per stored state, not on each replay.
    ticks = sum(t.info["prefix_ticks"] for t in tasks)
    calls = sum(t.info["prefix_calls"] for t in tasks)
    initial_ticks, initial_calls = ticks, calls
    groups = valid = changed = mixed = 0
    counts = Counter()
    costs = Counter()
    # Reserve the worst *whole* group before choosing its difficulty. No truncated
    # groups, budget overshoot, or preference for cheap tasks in the last draw.
    reserve = GROUP_SIZE * max(task.max_steps for task in tasks)
    while ticks + reserve * ACTION_STEPS <= budget.ticks and calls + reserve <= budget.calls:
        task = replay.draw()[0]
        group = await gather_rollouts(
            sample(policy, task, decisions.getrandbits(64)) for _ in range(GROUP_SIZE)
        )
        spent = sum(t.info.get("physics_steps", 0) for t in group)
        ticks += spent
        calls += sum(t.num_steps for t in group)
        previous = policy.logits.copy()
        useful = policy.update([group], turn_credit=method == "turn_grpo")
        rewards = [t.reward for t in group]
        mixed += min(rewards) != max(rewards)
        if adaptive:
            replay.record(task.id, rewards, spent, bool(useful))
        counts[task.info["difficulty"]] += 1
        costs[task.info["difficulty"]] += spent
        valid += useful
        changed += any(value != previous.get(key, 0.0) for key, value in policy.logits.items())
        groups += 1
    if not groups:
        raise ValueError("Budget must cover scene prefixes and at least one full rollout group")
    return policy, {
        "groups": groups, "valid_groups": valid, "changed_groups": changed,
        "valid_fraction": valid / groups, "valid_per_10k_ticks": valid * 1e4 / ticks,
        "physics_steps": ticks, "tool_calls": calls, "prefix_ticks": initial_ticks,
        "prefix_calls": initial_calls, "group_counts": dict(counts), "rollout_ticks": dict(costs),
        "mixed_outcome_groups": mixed,
        "locate_prob": policy.observation_probs,
    }


async def score(policy: TabletopPolicy, tasks: list[Task], seed: int) -> dict:
    decisions = random.Random(f"evaluation:{seed}")
    scores = {name: [] for name in HELDOUT}
    ticks = calls = 0
    for start in range(0, len(tasks), 8):
        results = await gather_rollouts(
            sample(policy, task, decisions.getrandbits(64)) for task in tasks[start:start + 8]
        )
        for traj in results:
            scores[traj.task.info["difficulty"]].append(traj.reward)
            ticks += traj.info.get("physics_steps", 0)
            calls += traj.num_steps
    rates = {name: mean(values) for name, values in scores.items()}
    return {
        "success_rate": rates,
        "overall": mean(rates.values()),
        "recovery": mean(rates[name] for name in RECOVERY),
        "compound": mean(rates[name] for name in rates if name.startswith("pair_")),
        "avg_tool_calls": calls / len(tasks), "avg_physics_steps": ticks / len(tasks),
    }


async def run_seed(seed: int, n: int, train_n: int, budget: Budget, output_dir: Path | None) -> dict:
    # Even/odd split prevents a training scene in one run leaking into another's test set.
    rng = random.Random(f"scenes:{seed}")
    train_ids = [2 * i for i in rng.sample(range(2**40), train_n)]
    test_ids = [2 * i + 1 for i in rng.sample(range(2**40), n)]
    recovery = scenes(train_ids, TRAIN)
    full = scenes(train_ids, tuple(FULL_START.get(c, c) for c in TRAIN))
    heldout = scenes(test_ids, HELDOUT)
    if output_dir:
        paths = [output_dir / f"tabletop_{split}.jsonl" for split in ("train", "val")]
        for path in paths:
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite {path}")
        save_tasks(recovery, path=paths[0])
        save_tasks(heldout, path=paths[1])

    methods = {}
    with rollout_phase("offline"):
        for mode in ("retry", "observe", "feedback", "guarded", "learned"):
            name = "untrained" if mode == "learned" else mode
            methods[name] = await score(TabletopPolicy(mode, seed), heldout, seed)
        for name, tasks, adaptive, method in (
            ("full_outcome", full, False, "grpo"),
            ("uniform_outcome", recovery, False, "grpo"),
            ("adaptive_outcome", recovery, True, "grpo"),
            ("uniform_turn", recovery, False, "turn_grpo"),
            ("adaptive_turn", recovery, True, "turn_grpo"),
        ):
            model, training = await fit(tasks, seed, method, adaptive, budget)
            methods[name] = {"training": training, **await score(model, heldout, seed)}
    return {"seed": seed, "train_ids": train_ids, "test_ids": test_ids, "methods": methods}


def summarize(runs: list[dict]) -> dict:
    """Resample whole paired runs, not correlated episodes sharing a policy or scene."""
    indices = np.random.default_rng(0).integers(len(runs), size=(4000, len(runs)))

    def estimate(values: np.ndarray) -> dict:
        interval = None
        if len(runs) > 1:
            interval = np.quantile(values[indices].mean(axis=1), [0.025, 0.975]).tolist()
        return {"mean": float(values.mean()), "ci95": interval,
                "sd": float(values.std(ddof=1)) if len(runs) > 1 else None}

    series = {}
    for name in runs[0]["methods"]:
        rows = [r["methods"][name] for r in runs]
        fields = ("overall", "recovery", "compound", "avg_tool_calls", "avg_physics_steps")
        metrics = {key: np.array([row[key] for row in rows]) for key in fields}
        for key in HELDOUT:
            metrics[key] = np.array([row["success_rate"][key] for row in rows])
        if "training" in rows[0]:
            for key in ("groups", "valid_groups", "mixed_outcome_groups", "changed_groups", "valid_fraction",
                        "valid_per_10k_ticks", "physics_steps", "tool_calls"):
                metrics[key] = np.array([row["training"][key] for row in rows])
        series[name] = metrics
    differences = {}
    for a, b in (
        ("uniform_outcome", "full_outcome"), ("uniform_turn", "uniform_outcome"),
        ("adaptive_outcome", "uniform_outcome"), ("adaptive_turn", "uniform_turn"),
        ("adaptive_turn", "adaptive_outcome"), ("adaptive_turn", "guarded"),
    ):
        differences[f"{a} - {b}"] = {
            k: estimate(v - series[b][k]) for k, v in series[a].items() if k in series[b]
        }
    return {"methods": {name: {k: estimate(v) for k, v in metrics.items()}
                        for name, metrics in series.items()}, "paired_deltas": differences}


async def experiment(seed: int, n: int, output_dir: Path | None, *, runs: int = 5,
                     train_n: int = 2, budget: Budget = Budget()) -> dict:
    if min(n, train_n, runs, budget.ticks, budget.calls) <= 0:
        raise ValueError("Scene counts, runs and budgets must be positive")
    results = [await run_seed(seed + i, n, train_n, budget, output_dir if i == 0 else None)
               for i in range(runs)]
    return {
        "policy_type": "CPU Bernoulli tactic selector + scripted control",
        "budget_per_training_run": asdict(budget), "group_size": GROUP_SIZE,
        "heldout_per_condition": n, "recovery_conditions": RECOVERY,
        "interval": "paired run bootstrap, 4000 draws; null for one run",
        "summary": summarize(results), "runs": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11768, help="first of consecutive run seeds")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--scenes", type=int, default=8, help="held-out scenes per condition and run")
    parser.add_argument("--train-scenes", type=int, default=2)
    parser.add_argument("--budget-ticks", type=int, default=Budget.ticks)
    parser.add_argument("--budget-calls", type=int, default=Budget.calls)
    parser.add_argument("--write-splits", nargs="?", const=Path("data"), type=Path, metavar="DIR",
                        help="export first run's snapshots without overwriting existing splits")
    args = parser.parse_args()
    report = asyncio.run(experiment(args.seed, args.scenes, args.write_splits, runs=args.runs,
                                    train_n=args.train_scenes,
                                    budget=Budget(args.budget_ticks, args.budget_calls)))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
