"""Audit the Qwen matrix directly from downloaded episodes and PEFT checkpoints."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np
from safetensors.numpy import load

from scripts.tabletop_qwen import BATCH, GROUP, METHODS, TEST, summarize


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(path):
    with ZipFile(path) as archive:
        report = json.loads(archive.read('report.json'))
        conf = report['config']
        arm = conf.get('preserve')
        memory = None
        if arm:
            require(conf['branch'] == 'value', 'unmatched replay algorithm')
            require(('reference' in report) == (arm in ('kl', 'joint')), 'wrong reference arm')
            require(('cue_memory.json' in archive.namelist()) == (arm in ('history', 'joint')), 'wrong memory arm')
            if arm in ('history', 'joint'):
                memory = json.loads(archive.read('cue_memory.json'))
        rows = defaultdict(list)
        with gzip.open(archive.open('episodes.jsonl.gz'), 'rt') as src:
            for line in src:
                r = json.loads(line)
                rows[r['phase']].append(r)
        if 'sft' in report:
            demos = rows['demo']
            require([d['task'] for d in demos] == report['pool'], 'demonstration split')
            require(sum(d['reward'] for d in demos) == report['sft']['successes'], 'demo count')
            require(sum(d['ticks'] for d in demos) == report['sft']['ticks'], 'demo cost')
            warm = load(archive.read('sft/adapter_model.safetensors'))
            require(sum(v.size for v in warm.values()) == report['trainable'] and
                    all(np.isfinite(v).all() for v in warm.values()), 'invalid SFT checkpoint')
        if report['updates'] or 'sft' in report:
            weights = load(archive.read('adapter_model.safetensors'))
            require(sum(v.size for v in weights.values()) == report['trainable'], 'adapter size')
            require(all(np.isfinite(v).all() for v in weights.values()), 'nonfinite adapter')
            require(any('lora_B' in k and np.any(v) for k, v in weights.items()), 'unchanged adapter')
    result = {k: conf[k] for k in ('model', 'seed', 'method', 'free')}
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    result.update(archive=path.name, sha256=digest,
                  revision=report['revision'], gpu=report['gpu'], seconds=report['seconds'])
    train_ids = {k.split('.')[1] for k in report['pool']}
    test_ids = {k.split('.')[1] for k in report['test']}
    require(train_ids.isdisjoint(test_ids), 'scene leakage')
    phases = ('before', 'warm', 'after', 'train') if 'sft' in report else ('before', 'after', 'train')
    for phase in phases:
        samples = rows[phase]
        cost = Counter(report['prefix'] if phase == 'train' else {})
        for r in samples:
            require(r['turns'][-1]['ticks'] == r['ticks'], 'inconsistent ticks')
            require(r['reward'] in (0., 1.), 'invalid binary reward')
            cost.update(ticks=r['ticks'], calls=len(r['turns']),
                        prompt=sum(len(t['prompt_ids']) for t in r['turns']),
                        sampled=sum(len(t['sample']) for t in r['turns']))
        if phase == 'train' and conf.get('branch'):
            for step in report['steps']:
                if 'retention' in step:
                    info = step['retention']
                    prompts = report['reference']['prompts']
                    require(len(info['indices']) == BATCH and math.isfinite(info['kl']) and info['kl'] >= -1e-6,
                            'invalid retention batch')
                    cost.update(prompt=sum(len(prompts[i]) for i in info['indices']), sampled=BATCH)
                elif 'reference' in report:
                    require(not step['valid_groups'], 'missing retention batch')
                for root in step['decisions']:
                    cost.update(prompt=len(root['prompt_ids']), sampled=1)
        recorded = report if phase == 'train' else report[phase]
        require(dict(cost) == recorded['cost'], f'{phase} cost')
        result[phase + '_episodes'] = len(samples)
        result[phase + '_unparsed'] = sum(not t['parsed'] for r in samples for t in r['turns'])
        result[phase + '_calls'] = cost['calls']
        if phase != 'train':
            require([r['task'] for r in samples] == report['test'], 'evaluation order')
            require(len(set(report['test'])) == len(TEST) * conf['scenes'] == len(samples), 'test set')
            summary = summarize(samples)
            for key, value in summary.items():
                require(value == recorded[key], f'{phase} {key} mismatch')
                if key != 'by_condition':
                    result[f'{phase}_{key}'] = value
            result.update({f'{phase}_{k}': v for k, v in summary['by_condition'].items()})
    require(cost['ticks'] <= conf['ticks'] and cost['calls'] <= conf['calls'] and
            cost['prompt'] + cost['sampled'] <= conf['tokens'], 'budget exceeded')
    steps = report['steps']
    require(len(steps) <= conf['steps'] and len(rows['train']) == len(steps) * BATCH * GROUP, 'steps')
    evidence = {}
    for i, step in enumerate(steps):
        group = rows['train'][i * BATCH * GROUP:(i + 1) * BATCH * GROUP]
        require([r['task'] for r in group] == [t for t in step['tasks'] for _ in range(GROUP)]
                and set(step['tasks']) <= set(report['pool']), 'group membership')
        require(math.isclose(mean(r['reward'] for r in group), step['reward']), 'step reward')
        if conf.get('branch'):
            require(len(step['decisions']) == BATCH, 'root count')
            for j, root in enumerate(step['decisions']):
                siblings = group[j * GROUP:(j + 1) * GROUP]
                require(all(r['initial'] == siblings[0]['initial'] and r['prefix'] == siblings[0]['prefix']
                            and r['task'] == root['task'] for r in siblings), 'unmatched histories')
                require(sum(r['ticks'] for r in siblings) == root['ticks'], 'branch cost')
                utilities = [r['reward'] - conf['tick_penalty'] * r['ticks'] / 1000 for r in siblings]
                require(utilities == root['utility'], 'branch utility')
                if conf['branch'] in ('uniform', 'value'):
                    require([r['choice'] for r in siblings] == [0, 1] * (GROUP // 2), 'unpaired actions')
                    q = [mean(utilities[a::2]) for a in (0, 1)]
                    if memory is not None and siblings[0]['prefix']:
                        prefix = siblings[0]['prefix']
                        if json.loads(prefix[-1]['observation'])['status'] == 'next':
                            cue = json.loads(siblings[0]['initial'])['status']
                            entry = evidence.setdefault(cue, {'count': 0, 'total_gap': 0.})
                            entry['count'] += 1
                            entry['total_gap'] += q[1] - q[0]
                    p = root['p_locate']
                    baseline = (1-p)*q[0] + p*q[1]
                    require(0 <= p <= 1 and math.isclose(max(q) - baseline, root['gain'], abs_tol=1e-12),
                            'decision gain')
                    for a, prob in enumerate((1-p, p)):
                        require(math.isclose(root['weights'][a], 2*prob*(q[a]-baseline), abs_tol=1e-12),
                                'incorrect action weighting')
    updates = sum((s['grad_norm'] or 0) > 0 for s in steps)
    require(updates == report['updates'], 'update count')
    result.update(updates=updates, ticks=cost['ticks'], inference_tokens=cost['prompt'] + cost['sampled'],
                  groups=BATCH * len(steps), valid_groups=sum(s['valid_groups'] for s in steps),
                  mixed_groups=sum(s['mixed_groups'] for s in steps))
    if conf.get('branch'):
        result['method'] = arm or conf['branch']
    if arm:
        if memory is not None:
            require(memory == evidence, 'cue evidence does not match training branches')
        if 'reference' in report:
            ref = report['reference']
            require(len(ref['prompts']) == len(ref['logp']) == 8 and ref['temperature'] == report['temperature'],
                    'wrong retention anchors or temperature')
            require(sum(map(len, ref['prompts'])) == report['prefix']['prompt'] and
                    len(ref['prompts']) == report['prefix']['sampled'], 'unbilled reference scores')
        probe = report['history_probe']['rows']
        require(len(probe) == 2 * conf['scenes'], 'incomplete probe')
        gaps = []
        for a, b in zip(probe[::2], probe[1::2], strict=True):
            require(a['next'] == b['next'] and json.loads(a['next'])['status'] == 'next', 'mismatched sensor')
            require([json.loads(x['initial'])['status'] for x in (a, b)] == ['table_shake', 'bright_light'],
                    'mismatched cues')
            require(all(0 <= x['p_locate'] <= 1 for x in (a, b)), 'probe probability')
            gaps.append(a['p_locate'] - b['p_locate'])
        result['cue_gap'] = mean(gaps)
        result['ready_locate'] = mean(r['turns'][0]['sample'][0] for r in rows['after']
                                      if json.loads(r['initial'])['status'] == 'ready')
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    data, pairs, budgets, revisions = {}, {}, set(), defaultdict(set)
    branches = set()
    for path in sorted(args.directory.glob('qwen*.zip')):
        row, report = audit(path)
        model, seed = row['model'], row['seed']
        method = 'xml' if row['free'] else row['method']
        key = (model, method, seed)
        require(key not in data, 'duplicate run')
        data[key] = row
        require(pairs.setdefault(seed, report['test']) == report['test'], 'unpaired scenes')
        budgets.add(tuple(report['config'][k] for k in ('ticks', 'calls', 'tokens', 'steps')))
        revisions[model].add(row['revision'])
        if report['config'].get('branch'):
            branches.add((row['gpu'], report['compute_dtype'], report['config']['explore_temperature'],
                          report['config']['tick_penalty'], report['temperature'], report['lr']))
    require(len(budgets) == 1 and all(len(r) == 1 for r in revisions.values()), 'unmatched setup')
    if branches:
        from scripts.branch_tabletop import summarize_runs

        require(len(branches) == len(revisions) == 1 and len(pairs) >= 3, 'unpaired branch setup')
        fields = ('seed', 'method', 'ticks', 'inference_tokens', 'groups', 'valid_groups', 'updates',
                  'after_overall', 'after_recovery', 'after_history', 'after_transfer')
        if any('cue_gap' in row for row in data.values()):
            fields += ('cue_gap', 'ready_locate')
            for seed in pairs:
                initial = [r['before_overall'] for r in data.values() if r['seed'] == seed]
                require(len(set(initial)) == 1, 'unpaired starting policy')
        summary = summarize_runs([{k: row[k] for k in fields} for row in data.values()])
        summary['archives'] = list(data.values())
        with (args.directory / 'summary.json').open('x') as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        print(json.dumps(summary['means'], indent=2))
        return
    summary = {}
    metrics = ('overall', 'recovery', 'history', 'transfer', 'glare', 'pair_cascade')
    for model in sorted(revisions):
        seeds = sorted(pairs)
        require(len(seeds) >= 3, 'need at least three independent seeds')
        for method in (*METHODS, 'xml'):
            runs = [data[model, method, seed] for seed in seeds]
            out = {k: mean(row[k] for row in runs) for k in ('updates', 'ticks', 'inference_tokens')}
            for metric in metrics:
                for phase in ('before', 'after'):
                    k = phase + '_' + metric
                    out[k] = mean(r[k] for r in runs)
                delta = [r['after_' + metric] - r['before_' + metric] for r in runs]
                out['delta_' + metric] = {'mean': mean(delta), 'sd': stdev(delta), 'by_seed': delta}
            if method.startswith('adaptive_'):
                other = method.replace('adaptive_', 'uniform_')
                out['paired_vs_uniform'] = {k: [data[model, method, s]['after_' + k] -
                                                  data[model, other, s]['after_' + k] for s in seeds]
                                            for k in metrics}
            summary[f'{model}/{method}'] = out
            print(model, method, *(round(out[x], 4) for x in ('before_overall', 'after_overall',
                  'before_recovery', 'after_recovery', 'after_history', 'after_transfer', 'updates')))
    with (args.directory / 'runs.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(data.values()))))
        writer.writeheader()
        writer.writerows(data.values())
    with (args.directory / 'summary.json').open('x') as f:
        json.dump({'seeds': sorted(pairs), 'methods': summary}, f, indent=2, allow_nan=False)
    print('audited', len(data), 'runs;', {k: sum(r[k] for r in data.values()) for k in
          ('train_episodes', 'before_episodes', 'after_episodes', 'updates', 'ticks', 'inference_tokens')})


if __name__ == '__main__':
    main()
