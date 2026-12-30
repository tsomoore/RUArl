"""Build a private Kaggle script from an explicit allowlist, without user files."""

import argparse
import json
from pathlib import Path

from scripts.branch_tabletop import ARMS
from scripts import preserve

FILES = (
    'scripts/tabletop_qwen', 'scripts/branch_tabletop', 'scripts/audit_qwen', 'scripts/preserve',
    'scottyrl/__init__', 'scottyrl/config', 'scottyrl/advantages', 'scottyrl/policy',
    'scottyrl/tabletop_policy', 'scottyrl/types', 'scottyrl/train/__init__',
    'scottyrl/train/replay', 'scottyrl/train/counterfactual', 'scottyrl/agents/__init__',
    'scottyrl/agents/base', 'scottyrl/agents/xml_tool_call', 'scottyrl/envs/__init__',
    'scottyrl/envs/base', 'scottyrl/envs/tabletop',
    'scottyrl/envs/tabletop_physics',
)

RUN = '''
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock

log_lock = Lock()


def emit(line):
    with log_lock:
        print(line, flush=True)

os.environ.update(USE_TF='0', HF_HUB_DISABLE_PROGRESS_BARS='1', TOKENIZERS_PARALLELISM='false',
                  PYTORCH_ALLOC_CONF='expandable_segments:True', PYTHONUNBUFFERED='1')
gpus = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True)
print(gpus, flush=True)
workers = min(len(arms), len(gpus.strip().splitlines()))
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.6',
                'peft==0.18.1', 'mujoco==3.3.2', 'pyyaml'], check=True)
with TemporaryDirectory() as work:
    root = Path(work)
    for name, text in sources.items():
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)
    def train(device, arm):
        tag = f'qwen4_{arm}_{seed}'
        method = ['--branch', 'value', '--preserve', arm] if retained else ['--branch', arm]
        emit(f'CF_START {tag}')
        cmd = [sys.executable, '-u', '-m', 'scripts.tabletop_qwen', '--model', 'Qwen/Qwen3-4B',
               '--low-memory', *method, '--explore-temperature', '6', '--seed', str(seed),
               '--output', tag]
        if smoke:
            cmd.extend(['--steps', '2', '--scenes', '1'])
        logfile = root / (tag + '.log')
        with logfile.open('w') as log, subprocess.Popen(
                cmd, cwd=root, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device)),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                emit(f'[{tag}] {line.rstrip()}')
            if proc.wait():
                raise RuntimeError('Training failed: ' + tag)
        logfile.rename(root / tag / 'train.log')
        archive = shutil.make_archive(str(Path.cwd() / tag), 'zip', root / tag)
        result = subprocess.check_output([sys.executable, '-c',
                                          'from pathlib import Path; from scripts.audit_qwen import audit; '
                                          'import sys; print(audit(Path(sys.argv[1]))[0])', archive],
                                         cwd=root, text=True)
        emit(result.strip())
        emit(f'CF_SAVED {tag}')

    def lane(device):
        for arm in arms[device::workers]:
            train(device, arm)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lane, range(workers)))
'''


def build(directory, owner, seed, smoke, arms):
    directory.mkdir(exist_ok=False, parents=True)
    retained = arms[0] in preserve.ARMS
    series = 'preserve' if retained else 'cf'
    slug = f'rua-{series}-{"smoke" if smoke else "paired"}-{seed}'
    source = {f'{name}.py': Path(f'{name}.py').read_text() for name in FILES}
    code = f'seed = {seed}\nsmoke = {smoke}\narms = {arms!r}\nretained = {retained}\nsources = {source!r}\n' + RUN
    compile(code, 'train.py', 'exec')
    (directory / 'train.py').write_text(code)
    metadata = dict(id=f'{owner}/{slug}', title=slug.replace('-', ' ').title(), code_file='train.py',
                    language='python', kernel_type='script', is_private=True, enable_gpu=True,
                    enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[])
    (directory / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
    print(metadata['id'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--preserve', action='store_true')
    parser.add_argument('--arms', nargs='+', choices=(*ARMS, *preserve.ARMS))
    args = parser.parse_args()
    choices = preserve.ARMS if args.preserve else ARMS
    arms = args.arms or (choices[-1:] if args.smoke else choices)
    if not set(arms) <= set(choices) or len(set(arms)) != len(arms):
        parser.error('Choose distinct arms in the selected experiment')
    build(args.directory, args.owner, args.seed, args.smoke, arms)
