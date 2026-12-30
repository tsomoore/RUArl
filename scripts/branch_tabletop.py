"""Budgeted decision-point comparisons, shared by the local and Qwen policies."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, dataclass
import gzip
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev

from scottyrl.agents.xml_tool_call import parse_tool_call
from scottyrl.envs.tabletop import HISTORY, TRAIN, TabletopEnv, make_scene
from scottyrl.tabletop_policy import TabletopPolicy, _format_tool_call, _parse_last_obs
from scottyrl.train.counterfactual import DecisionReplay, compare
from scottyrl.types import Task
from scripts.tabletop_qwen import BATCH, CONTEXT, GROUP, TEST, Cost, continue_batch, credit, evaluate
from scripts import preserve

ARMS = ('turn', 'sampled', 'uniform', 'value')


@dataclass
class Anchor:
    env: TabletopEnv
    initial: str
    prefix: list[dict]

    @property
    def observation(self):
        return _parse_last_obs(self.prefix[-1]['observation'] if self.prefix else self.initial)

    def row(self, key):
        # Only the public goal, sensor text and action history enter prompt().
        return dict(task=key, condition=self.env.task.info['difficulty'], goal=self.env.task.goal,
                    initial=self.initial, turns=list(self.prefix), reward=0., ticks=0)

    async def advance(self, action):
        obs = await self.env.step(parse_tool_call(action))
        if obs.done:
            raise ValueError('Prefix consumed the recovery decision')
        self.prefix.append(dict(action=action, observation=obs.text))


async def anchors(seed: int):
    """Pay for each shared prefix once; never reset the horizon at a branch."""
    bank = {}
    cost = Cost()
    for i in range(2):
        for condition in (*TRAIN, *HISTORY):
            task = await asyncio.to_thread(make_scene, 2 * (seed + i), condition)
            env = TabletopEnv(task)
            point = Anchor(env, (await env.reset()).text, [])
            cost.ticks += task.info['prefix_ticks']
            cost.calls += task.info['prefix_calls']
            bank[task.id] = point
            if 'second' in task.info:
                # Blue starts have the same 'next' sensor status but different histories.
                await point.advance(_format_tool_call('pick', point.observation.block))
                await point.advance(_format_tool_call('place', point.observation.target))
                if point.observation.status != 'next':
                    raise ValueError('Failed to reach the second block')
            elif condition == 'occluded':
                # Keep both the pre-scan state and the once-occluded decision.
                point = Anchor(env.fork(), point.initial, [])
                await point.advance(_format_tool_call('locate'))
                bank[task.id + '.rescan'] = point
            cost.ticks += point.env.physics_steps
            cost.calls += len(point.prefix)
    return bank, cost


def _decision_tasks(bank):
    return [Task(p.env.task.goal, key, p.env.task.max_steps - len(p.prefix),
                 {'status': p.observation.status}) for key, p in bank.items()]


async def branch_batch(engine, bank, keys, seed, cost, intervene):
    points = [bank[k] for k in keys]
    prompts = [engine.prompt(p.row(k), p.env.tool_docs) for p, k in zip(points, keys)]
    if any(len(ids) + 1 > CONTEXT for ids in prompts):
        raise ValueError('Decision prompt exceeds context reservation')
    # Exactly one forward pass per anchor, shared by all four root actions.
    probabilities = engine.locate_probabilities(prompts)
    cost.prompt += sum(map(len, prompts))
    cost.sampled += len(prompts)  # one two-logit score per root, same in every arm
    roots, rows, envs = [], [], []
    for key, point, prob in zip(keys, points, probabilities, strict=True):
        pick = _format_tool_call('pick', point.observation.block)
        locate = _format_tool_call('locate')
        rng = random.Random(f'root:{seed}:{key}')
        for j in range(GROUP):
            choice = j % 2 if intervene else int(rng.random() < prob)
            roots.append(locate if choice else pick)
            row = point.row(key)
            row['choice'] = choice
            rows.append(row)
            envs.append(point.env.fork())
    await continue_batch(engine, envs, rows, random.Random(f'suffix:{seed}'), cost, roots=roots)
    for row in rows:
        # Prefix calls were paid at bank creation. Do not train them or count them twice.
        n = len(bank[row['task']].prefix)
        row['prefix'], row['turns'] = row['turns'][:n], row['turns'][n:]
    return rows, prompts, probabilities


def _group_loss(group, prompt, p, args, sampler):
    key = group[0]['task']
    ticks = sum(r['ticks'] for r in group)
    utilities = [r['reward'] - args.tick_penalty * r['ticks'] / 1000 for r in group]
    log = dict(task=key, prompt_ids=prompt, p_locate=p, ticks=ticks, utility=utilities)
    if args.branch in ('uniform', 'value'):
        if [r['choice'] for r in group] != [0, 1] * (GROUP // 2):
            raise ValueError('Expected both interventions in each pair')
        result = compare(utilities, p)
        tokens = len(prompt) + 1 + sum(len(t['prompt_ids']) + len(t['sample'])
                                      for r in group for t in r['turns'])
        log['budget_share'] = ticks / args.ticks + tokens / args.tokens
        sampler.record_branch(key, result, log['budget_share'])
        log.update(q=[result.pick, result.locate], gain=result.gain, advantages=result.advantages,
                   weights=result.weights())
        # Keep zero-valued roots in the batch denominator. These coefficients
        # are policy-weighted, NOT unweighted likelihoods of forced actions.
        return [(prompt, [a], w) for a, w in enumerate(log['weights'])], log
    if args.branch == 'sampled':
        # Sampled-root control: same utility, same root-only objective. Leave
        # one's own sample out of the baseline to avoid finite-group shrinkage.
        center = mean(utilities)
        weights = [(u - center) * GROUP / (GROUP - 1) for u in utilities]
        log['weights'] = weights
        return [(prompt, [r['choice']], w) for r, w in zip(group, weights)], log
    # Existing turn-GRPO control: binary endpoint plus progress, every decision.
    examples = []
    for row, values in zip(group, credit(group, True), strict=True):
        for index, (turn, v) in enumerate(zip(row['turns'], values, strict=True)):
            turn['credit'] = v
            if v and index == 0:
                examples.append((prompt, [row['choice']], v))
            elif v and turn['sample']:
                examples.append((turn['prompt_ids'], turn['sample'], v))
    return examples, log


async def _history_probe(engine, tasks):
    points, prompts = [], []
    cost = Cost()
    for task in tasks:
        if task.info['difficulty'] not in HISTORY:
            continue
        env = TabletopEnv(task)
        point = Anchor(env, (await env.reset()).text, [])
        await point.advance(_format_tool_call('pick', point.observation.block))
        await point.advance(_format_tool_call('place', point.observation.target))
        if point.observation.status != 'next':
            raise ValueError('History probe did not reach the switch')
        points.append(point)
        ids = engine.prompt(point.row(task.id), env.tool_docs)
        prompts.append(ids)
        cost.ticks += env.physics_steps
        cost.calls += len(point.prefix)
        cost.prompt += len(ids)
        cost.sampled += 1
    if any(a.observation != b.observation for a, b in zip(points[::2], points[1::2], strict=True)):
        raise ValueError('History probe requires identical current observations')
    records = []
    for start in range(0, len(points), 8):
        records.extend(preserve.paired_probe(engine, points[start:start+8], prompts[start:start+8]))
    return {'rows': records, 'cost': asdict(cost)}


async def train_branches(args, engine, optimizer, stream):
    bank, cost = await anchors(args.seed)
    tasks = _decision_tasks(bank)
    sampler = DecisionReplay(tasks, GROUP, args.seed, adaptive=args.branch == 'value')
    arm = getattr(args, 'preserve', None)
    memory = preserve.CueMemory() if arm in ('history', 'joint') else None
    if arm:
        engine.memory = memory
    normal = preserve.normal_prompts(engine, bank) if arm in ('kl', 'joint') else []
    if normal:
        if any(len(x) + 1 > CONTEXT for x in normal):
            raise ValueError('Reference prompt exceeds context reservation')
        cost.prompt += sum(map(len, normal))
        cost.sampled += len(normal)
    reserve = BATCH * GROUP * max(t.max_steps for t in tasks)
    extra = BATCH * (1 + max(map(len, normal))) if normal else 0
    if not cost.fits(args, reserve, extra):
        raise ValueError('Budget cannot cover prefixes and a complete branch batch')
    retention = preserve.Retention(engine, normal) if normal else None
    test = await asyncio.to_thread(lambda: [make_scene(2 * (args.seed + i) + 1, c)
                                            for i in range(args.scenes) for c in TEST])
    report = dict(prefix=asdict(cost), steps=[], pool=list(bank), test=[t.id for t in test],
                  before=await evaluate(engine, test, args.seed, stream, 'before', progress=True))
    if retention:
        report['reference'] = {'prompts': normal, 'logp': retention.reference.tolist(),
                               'temperature': retention.temperature, 'weight': preserve.KL_WEIGHT}
    if memory is not None:
        report['memory_temperature'] = preserve.MEMORY_TEMPERATURE
    print('base', report['before']['overall'], flush=True)
    temperature = engine.temperature
    engine.temperature = args.explore_temperature or temperature
    for step in range(1, args.steps + 1):
        if not cost.fits(args, reserve, extra):
            break
        candidates = list(sampler.history)
        distribution = (sampler.probabilities(candidates) if sampler.adaptive
                        else [1 / len(candidates)] * len(candidates))
        keys = [task.id for task in sampler.draw(BATCH)]
        rows, prompts, probs = await branch_batch(engine, bank, keys, f'{args.seed}:{step}', cost,
                                                 args.branch in ('uniform', 'value'))
        examples, comparisons = [], []
        valid = mixed = 0
        for i, (prompt, p) in enumerate(zip(prompts, probs, strict=True)):
            group = rows[i * GROUP:(i + 1) * GROUP]
            mixed += len({r['reward'] for r in group}) > 1
            batch, details = _group_loss(group, prompt, p, args, sampler)
            valid += any(w != 0 for _, _, w in batch)
            comparisons.append(details)
            examples.extend(batch)
        for row in rows:
            stream.write(json.dumps({'phase': 'train', 'step': step, **row}, allow_nan=False) + '\n')
        metrics = dict(step=step, tasks=keys, valid_groups=valid, mixed_groups=mixed,
                       reward=mean(r['reward'] for r in rows), grad_norm=None)
        if valid and retention:
            penalty, info = retention.batch(step, BATCH)
            metrics['grad_norm'] = engine.update(optimizer, examples, regularizer=penalty)
            metrics['retention'] = info
            cost.prompt += sum(len(normal[i]) for i in info['indices'])
            cost.sampled += len(info['indices'])
        elif valid:
            metrics['grad_norm'] = engine.update(optimizer, examples)
        if memory is not None:
            memory.observe(comparisons)
        metrics['cost'] = asdict(cost)
        print(json.dumps(metrics, allow_nan=False), flush=True)
        report['steps'].append({**metrics, 'decisions': comparisons,
                                'failure_distribution_before_draw': dict(zip(candidates, distribution))})
    engine.temperature = temperature
    print('final_eval', flush=True)
    report['after'] = await evaluate(engine, test, args.seed, stream, 'after', progress=True)
    if arm:
        report['history_probe'] = await _history_probe(engine, test)
    report['updates'] = sum((s['grad_norm'] or 0) > 0 for s in report['steps'])
    report['cost'] = asdict(cost)
    print('final', report['after']['overall'], flush=True)
    return report


class LocalPolicy:
    """CPU ablation: same two actions, keyed only by available public cues."""

    free = False
    temperature = 1.

    def __init__(self):
        self.policy = TabletopPolicy('learned')

    def prompt(self, row, docs):
        obs = _parse_last_obs(row['turns'][-1]['observation'] if row['turns'] else row['initial'])
        key = obs.status
        if key == 'next':
            key += ':' + _parse_last_obs(row['initial']).status
        return [key]

    def locate_probabilities(self, ids):
        return [1 / (1 + math.exp(-self.policy.logits.get(key, 0.) / self.temperature)) for key, in ids]

    def sample(self, ids, seed):
        rng = random.Random(seed)
        return [[int(rng.random() < p)] for p in self.locate_probabilities(ids)]

    def update(self, optimizer, examples):
        gradients = Counter()
        for prompt, action, weight in examples:
            p, = self.locate_probabilities([prompt])
            gradients[prompt[0]] += (action[0] - p) * weight / (len(examples) * self.temperature)
        for key, g in gradients.items():
            self.policy.logits[key] = self.policy.logits.get(key, 0.) + self.policy.lr * g
        return math.sqrt(sum(g * g for g in gradients.values()))


async def run_local(args):
    args.output.mkdir(parents=True, exist_ok=False)
    runs = []
    for seed in range(args.seed, args.seed + 100 * args.runs, 100):
        for branch in ARMS:
            cfg = argparse.Namespace(**{**vars(args), 'seed': seed, 'branch': branch, 'explore_temperature': None})
            path = args.output / f'{branch}_{seed}'
            path.mkdir()
            engine = LocalPolicy()
            with gzip.open(path / 'episodes.jsonl.gz', 'xt') as stream:
                report = await train_branches(cfg, engine, None, stream)
            report['config'] = {k: v for k,v in vars(cfg).items() if k != 'output'}
            report['logits'] = engine.policy.logits
            report['config'].update(model='local-bernoulli', method=branch, free=False)
            (path / 'report.json').write_text(json.dumps(report, allow_nan=False))
            runs.append(dict(seed=seed, method=branch, **report['cost'], updates=report['updates'],
                             groups=len(report['steps']) * BATCH,
                             valid=sum(s['valid_groups'] for s in report['steps']),
                             **{k: report['after'][k] for k in ('overall','recovery','history','transfer')}))
    summary = summarize_runs(runs)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary['means'], indent=2))


def summarize_runs(runs):
    retained = any(r['method'] in preserve.ARMS for r in runs)
    arms = preserve.ARMS if retained else ARMS
    by_arm = {a: {r['seed']: r for r in runs if r['method'] == a} for a in arms}
    seeds = sorted(by_arm[arms[0]])
    if not seeds or any(sorted(rows) != seeds for rows in by_arm.values()) or len(runs) != len(seeds)*len(arms):
        raise ValueError('Missing or duplicate paired runs')
    metrics = [k for k in runs[0] if k not in ('method','seed')]
    means = {a: {k: mean(r[k] for r in rows.values()) for k in metrics} for a, rows in by_arm.items()}
    paired = {}
    pairs = preserve.PAIRS if retained else [('uniform','sampled'), ('value','uniform'), ('value','turn')]
    for a, b in pairs:
        comparisons = {}
        for k in metrics:
            delta = [by_arm[a][s][k] - by_arm[b][s][k] for s in seeds]
            comparisons[k] = dict(mean=mean(delta), sd=stdev(delta) if len(delta)>1 else None, by_seed=delta)
        paired[f'{a}-{b}'] = comparisons
    return dict(seeds=seeds, runs=runs, means=means, paired=paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=37168)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--scenes', type=int, default=8)
    parser.add_argument('--steps', type=int, default=24)
    parser.add_argument('--ticks', type=int, default=120000)
    parser.add_argument('--calls', type=int, default=800)
    parser.add_argument('--tokens', type=int, default=180000)
    parser.add_argument('--tick-penalty', type=float, default=.05)
    args = parser.parse_args()
    if min(args.runs, args.scenes, args.steps) < 1 or not 0 <= args.tick_penalty < 1:
        parser.error('Expected positive counts and tick penalty in [0, 1)')
    asyncio.run(run_local(args))
