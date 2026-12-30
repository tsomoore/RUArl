"""Read-only viewer for the P1 sweep. Run with python scripts/qwen_progress.py."""

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
import time
from zipfile import BadZipFile, ZipFile
import zlib


ROOT = Path(__file__).resolve().parents[1] / 'runs/qwen_p1'
METHODS = ('full_outcome', 'uniform_outcome', 'adaptive_outcome', 'uniform_turn', 'adaptive_turn', 'xml')
RUNS = {f'qwen{scale}_{method}_{seed}': (scale, method, seed)
        for scale in ('1.7', '4') for method in METHODS for seed in (27168, 27268, 27368)}


def local_runs():
    complete = set()
    for tag in RUNS:
        path = ROOT / f'{tag}.zip'
        if not path.is_file():
            continue
        try:
            with ZipFile(path) as archive:
                if {'episodes.jsonl.gz', 'report.json'} <= set(archive.namelist()):
                    complete.add(tag)
        except BadZipFile:
            continue  # download in progress
    return complete


def log_status(text):
    step = updates = 0
    stage = '加载模型 / 基线评测'
    recent = []
    sft_step = 0
    for line in text.splitlines():
        if line.startswith(('base ', 'warm ')):
            stage = '训练中'
        elif line.startswith('{"sft_step":') and line.endswith('}'):
            sft_step = json.loads(line)['sft_step']
            stage = '专家示范微调'
        elif line == 'sft_eval':
            stage = 'SFT 后评测'
        elif line == 'final_eval':
            stage = '训练后评测'
        elif line.startswith('{"step":'):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # concurrent write
            step = row['step']
            updates += (row['grad_norm'] or 0) > 0
            cost = row['cost']
            recent.append({key: row[key] for key in ('step', 'reward', 'valid_groups', 'grad_norm')})
            # Same whole-batch reservation as scripts.tabletop_qwen.Cost.fits.
            last = (step >= 24 or cost['calls'] + 40 > 800 or cost['ticks'] + 8000 > 120000
                    or cost['prompt'] + cost['sampled'] + 40960 > 180000)
            stage = '训练后评测' if last else '训练中'
        elif line.startswith('final '):
            stage = '保存结果'
        elif line.startswith('Traceback (most recent call last)'):
            stage = '运行报错'
    return dict(step=step, updates=updates, stage=stage, recent=recent[-6:], sft_step=sft_step)


def evaluation_count(path, phase):
    # gzip.open expects a footer. A running writer has not emitted one yet,
    # and the last JSON line may still be split across compression blocks.
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    text = decoder.decompress(path.read_bytes())
    prefix = b'{"phase": "' + phase.encode() + b'"'
    return sum(line.startswith(prefix) and line.endswith(b'}\n')
               for line in text.splitlines(keepends=True))


def archived_log(local):
    # Completion time is not the same as the order of the methods in RUNS.
    for tag in sorted(local, key=lambda k: (ROOT / f'{k}.zip').stat().st_mtime_ns, reverse=True):
        try:
            with ZipFile(ROOT / f'{tag}.zip') as archive:
                if 'train.log' not in archive.namelist():
                    continue
                status = log_status(archive.read('train.log').decode(errors='replace'))
                return dict(tag=tag, **status)
        except (BadZipFile, FileNotFoundError):
            continue
    return {}


def kaggle_status():
    """Read only the local mirror of `kaggle kernels logs --follow`."""
    done, logs = set(), {}
    log = ROOT / 'kaggle.log'
    if not log.exists():
        return {'done': []}
    for line in log.read_text(errors='replace').splitlines():
        match = re.search(r'CF_(START|SAVED) (qwen4_\w+)', line)
        if match and match[2] in RUNS:
            if match[1] == 'START':
                logs[match[2]] = []
                done.discard(match[2])
            else:
                done.add(match[2])
                logs.pop(match[2], None)
        elif match := re.search(r'\[(qwen4_\w+)\] (.*)', line):
            if match[1] in logs:
                logs[match[1]].append(match[2])
    modified = log.stat().st_mtime
    result = dict(done=sorted(done), time=datetime.fromtimestamp(modified).strftime('%H:%M:%S'),
                  age=int(time.time() - modified))
    active = []
    for tag, lines in logs.items():
        status = dict(active=tag, **log_status('\n'.join(lines)))
        stage = '加载模型'
        for line in lines:
            if line.startswith('CF_EVAL '):
                fields = line.split()
                if len(fields) == 4 and fields[2].isdigit():
                    status['episodes'] = int(fields[2])
                    stage = '训练前评测' if fields[1] == 'before' else '训练后评测'
            elif line.startswith(('base ', '{"step":')):
                stage = '训练中'
                status.pop('episodes', None)
            elif line == 'final_eval':
                stage, status['episodes'] = '训练后评测', 0
            elif line.startswith('final '):
                stage = '保存结果'
            elif line.startswith('Traceback (most recent call last)'):
                stage = '运行报错'
        status['stage'] = stage
        active.append(status)
    if active:
        result.update(active[0], parallel=active[1:])
    return result


class Monitor:
    def __init__(self, session):
        self.session = session
        self.lock = Lock()
        self.next_check = 0
        self.cloud = {}
        self.failed = False
        self.last_active = {}
        self.error = ''

    def colab(self, command, *args):
        # Never show CLI diagnostics: a network error can contain a signed proxy URL.
        cmd = ['colab', '--no-public-api', command, '-s', self.session, *args]
        # Only replay an idempotent read whose TLS connection was cut short.
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
        if result.returncode and 'UNEXPECTED_EOF_WHILE_READING' in result.stderr + result.stdout:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
        result.check_returncode()
        return result.stdout

    def read_cloud(self):
        logs = set(self.colab('ls', '/content/p1_low').split())
        active = next((k for k in RUNS if k + '.log' in logs), None)
        # A failed archive listing must not discard a successful live log read.
        result = dict(done=self.cloud.get('done', []), active=active)
        if active:
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / 'train.log'
                self.colab('download', '/content/p1_low/' + active + '.log', str(path))
                result.update(log_status(path.read_text(errors='replace')))
                if result['recent']:
                    self.last_active = dict(tag=active, recent=result['recent'])
                phase = {'加载模型 / 基线评测': 'before', '训练后评测': 'after',
                         'SFT 后评测': 'warm'}.get(result['stage'])
                if phase:
                    episodes = Path(tmp) / 'episodes.jsonl.gz'
                    try:
                        self.colab('download', f'/content/p1_low/{active}/episodes.jsonl.gz', str(episodes))
                        result['episodes'] = evaluation_count(episodes, phase)
                    except (OSError, subprocess.SubprocessError, zlib.error):
                        # The model loads before the output directory exists.
                        result['episodes'] = None
        result['time'] = datetime.now().strftime('%H:%M:%S')
        try:
            names = set(self.colab('ls', '/content').split())
            result['done'] = [k for k in RUNS if k + '.zip' in names]
        except (OSError, subprocess.SubprocessError):
            result['archive_stale'] = True
        return result

    def status(self, remote):
        local = local_runs()
        with self.lock:
            if remote and len(local) != len(RUNS) and time.monotonic() >= self.next_check:
                try:
                    self.cloud = kaggle_status() if self.session == 'kaggle' else self.read_cloud()
                    self.failed = False
                    self.error = ''
                except (OSError, subprocess.SubprocessError) as exc:
                    self.failed = True
                    self.error = '读取超时' if isinstance(exc, subprocess.TimeoutExpired) else '日志连接中断'
                self.next_check = time.monotonic() + (1 if self.session == 'kaggle' else 25)
            last = self.last_active
            if not last or last['tag'] in local:
                last = archived_log(local)
            return dict(local=sorted(local), runs=RUNS, cloud=self.cloud, failed=self.failed,
                        error=self.error, last=last)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            data = Path(__file__).with_suffix('.html').read_bytes()
            mime = 'text/html'
        elif self.path in ('/local', '/progress'):
            data = json.dumps(self.server.monitor.status(self.path == '/progress')).encode()
            mime = 'application/json'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--p2', action='store_true')
    modes.add_argument('--cf', action='store_true')
    modes.add_argument('--preserve', action='store_true')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    if args.p2:
        ROOT = ROOT.with_name('qwen_p2')
        RUNS = {f'qwen4_{method}_{seed}': ('4', method, seed)
                for method in ('control', 'explore', 'sft')
                for seed in (27168, 27268, 27368)}
    if args.cf:
        ROOT = ROOT.with_name('qwen_cf')
        RUNS = {f'qwen4_{method}_{seed}': ('4', method, seed)
                for method in ('turn', 'sampled', 'uniform', 'value')
                for seed in (37168, 37268, 37368)}
        args.session = 'kaggle'
    if args.preserve:
        ROOT = ROOT.with_name('qwen_preserve')
        RUNS = {f'qwen4_{method}_{seed}': ('4', method, seed)
                for method in ('base', 'kl', 'history', 'joint')
                for seed in (47168, 47268, 47368)}
        args.session = 'kaggle'
    server.monitor = Monitor(args.session or ('rua-p2' if args.p2 else 'rua-p1-resume'))
    print(f'http://127.0.0.1:{args.port}/', flush=True)
    server.serve_forever()
