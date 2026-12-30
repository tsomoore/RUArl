"""Audit a P2 archive against its matched P1 split. Print the per-stage comparison."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.audit_qwen import audit, require


def compare(path):
    result, report = audit(path)
    cfg = report['config']
    seed = cfg['seed']
    arm = 'xml' if cfg['free'] else 'adaptive_turn'
    reference = path.parent.parent / 'qwen_p1' / f'qwen4_{arm}_{seed}.zip'
    with ZipFile(reference) as z:
        old = json.loads(z.read('report.json'))
    require(all(report[k] == old[k] for k in ('pool', 'test', 'group_size', 'temperature')), 'unpaired split')
    require(all(cfg[k] == old['config'][k] for k in ('method', 'steps', 'ticks', 'calls', 'tokens')), 'unpaired cap')
    if cfg['free']:
        require(cfg['nf4'] and report['bitsandbytes'] and report['sft']['successes'] > 0, 'missing QLoRA or SFT')
        result['sft'] = {k: v for k, v in report['sft'].items() if k != 'steps'}
        result['sft_updates'] = sum(s['grad_norm'] > 0 for s in report['sft']['steps'])
    else:
        expected = 1.5 if '_control_' in path.stem else 6.
        require(cfg['explore_temperature'] == expected and not cfg['nf4'], 'wrong exploration arm')
        result['training_temperature'] = expected
        other = 'explore' if expected == 1.5 else 'control'
        peer = path.with_name(f'qwen4_{other}_{seed}.zip')
        if peer.exists():
            with ZipFile(peer) as z:
                paired = json.loads(z.read('report.json'))
            require(all(report[k] == paired[k] for k in
                        ('gpu', 'compute_dtype', 'revision', 'before', 'temperature')), 'unmatched base')
            require(all(v == paired['config'][k] for k,v in cfg.items() if k != 'explore_temperature'),
                    'unmatched training settings')
            result['paired_peer'] = peer.name
    result['stages'] = {phase: {k: report[phase][k] for k in ('overall', 'recovery', 'history', 'transfer')}
                        for phase in ('before', 'warm', 'after') if phase in report}
    result['peak_bytes'] = report['peak_bytes']
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    path = parser.parse_args().archive
    row = compare(path)
    with path.with_suffix('.json').open('x') as out:
        json.dump(row, out, indent=2, allow_nan=False)
    print('AUDITED', path.stem, row['updates'], row['stages'], flush=True)
