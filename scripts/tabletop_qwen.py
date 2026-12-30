"""Budgeted Qwen3 LoRA experiments on the tabletop simulator.

Run as a module from the project root. GPU extras: torch, transformers==4.57.6,
peft==0.18.1 and mujoco==3.3.2. Each invocation starts from the base checkpoint.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from statistics import mean
import time

from scottyrl.advantages import compute_group_advantages, turn_credits
from scottyrl.agents.xml_tool_call import parse_tool_call
from scottyrl.envs.tabletop import (
    FULL_START, HELDOUT, HISTORY, RECOVERY, TRAIN, TRANSFER, TabletopEnv, make_scene,
)
from scottyrl.envs.tabletop_physics import ACTION_STEPS
from scottyrl.tabletop_policy import _format_tool_call, _parse_last_obs
from scottyrl.train.replay import FailureReplay

METHODS = ('full_outcome', 'uniform_outcome', 'adaptive_outcome', 'uniform_turn', 'adaptive_turn')
TEST = (*HELDOUT, *HISTORY, *TRANSFER)
GROUP = 4
BATCH = 2
CONTEXT = 1024
MAX_XML = 32
TACTIC = ('Select A: pick at the cached block coordinates or B: locate again. Empty means a '
          'failed grasp, occluded means no fresh reading, next means a new block. After a '
          'successful scan, pickup is automatic. Transport after grasp is automatic. '
          'Minimize wasted attempts. Answer A or B only.')
XML = ('Issue exactly one XML tool call and no other text: <tool>locate()</tool>, '
       '<tool>pick(x, y)</tool> or <tool>place(x, y)</tool>. Substitute integer coordinates. '
       'Use block for pick and target for place.')


@dataclass
class Cost:
    ticks: int = 0
    calls: int = 0
    prompt: int = 0
    sampled: int = 0

    def fits(self, args, reserve, extra_tokens=0):
        return (self.ticks + reserve * ACTION_STEPS <= args.ticks
                and self.calls + reserve <= args.calls
                and self.prompt + self.sampled + reserve * CONTEXT + extra_tokens <= args.tokens)


def summarize(rows):
    rates = {c: mean(r['reward'] for r in rows if r['condition'] == c) for c in TEST}
    return {'by_condition': rates, 'overall': mean(rates[c] for c in HELDOUT),
            'recovery': mean(rates[c] for c in RECOVERY), 'history': mean(rates[c] for c in HISTORY),
            'transfer': mean(rates[c] for c in TRANSFER), 'episodes': len(rows)}


def credit(group, turn):
    rewards = [r['reward'] for r in group]
    if turn:
        return turn_credits(rewards, [[s['delta'] for s in r['turns']] for r in group])
    values = compute_group_advantages(rewards) or [0.] * len(group)
    return [[v] * len(r['turns']) for v, r in zip(values, group, strict=True)]


class Qwen:
    def __init__(self, model, tokenizer, free):
        import torch
        from transformers import GenerationConfig

        self.model, self.tokenizer, self.free = model, tokenizer, free
        self.memory = None
        self.temperature = 0.8 if free else 1.5
        labels = [tokenizer.encode(c, add_special_tokens=False) for c in ('A', 'B')]
        if any(len(ids) != 1 for ids in labels) or labels[0] == labels[1]:
            raise ValueError('Expected distinct single-token choices A/B')
        self.labels = torch.tensor([ids[0] for ids in labels], device=model.device)
        # Use the same full categorical distribution in decoding and in the loss.
        self.generation = GenerationConfig(
            do_sample=True, temperature=self.temperature, top_k=0, top_p=1., max_new_tokens=MAX_XML,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )

    def prompt(self, row, docs):
        messages = [{'role': 'system', 'content': docs + '\n' + (XML if self.free else TACTIC)},
                    {'role': 'user', 'content': row['goal'] + '\n' + row['initial']}]
        for turn in row['turns']:
            messages.append({'role': 'assistant', 'content': turn['action']})
            messages.append({'role': 'user', 'content': turn['observation']})
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False)
        return self.memory.tag(ids, row) if self.memory is not None else ids

    def inputs(self, ids):
        return self.tokenizer.pad({'input_ids': ids}, padding=True, return_tensors='pt').to(self.model.device)

    def tactic_logits(self, ids):
        logits = self.model(**self.inputs(ids), use_cache=False, logits_to_keep=1).logits[:, -1]
        logits = logits.index_select(1, self.labels).float() / self.temperature
        return self.memory.mix(ids, logits) if self.memory is not None else logits

    def locate_probabilities(self, ids):
        """Detached root weights for an exact sum over the two tactics."""
        import torch

        with torch.no_grad():
            return self.tactic_logits(ids).softmax(-1)[:, 1].tolist()

    def sample(self, ids, seed):
        import torch

        torch.manual_seed(seed)
        with torch.no_grad():
            if not self.free:
                probs = self.tactic_logits(ids).softmax(-1)
                return torch.multinomial(probs, 1).tolist()
            batch = self.inputs(ids)
            out = self.model.generate(**batch, generation_config=self.generation)
            tokens = out[:, batch.input_ids.shape[1]:].tolist()
            eos = self.tokenizer.eos_token_id
            return [row[:row.index(eos) + 1] if eos in row else row for row in tokens]

    def update(self, optimizer, examples, *, regularizer=None):
        import torch

        if not examples:
            return None
        optimizer.zero_grad(set_to_none=True)
        # Transformers only checkpoints decoder layers in training mode. Both
        # Qwen3 attention and these adapters use zero dropout. Keep rollout
        # batching and the full-batch loss denominator independent of memory.
        checkpointed = self.model.is_gradient_checkpointing
        if checkpointed:
            self.model.train()
        microbatch = 1 if checkpointed else 4
        for start in range(0, len(examples), microbatch):
            batch = examples[start:start + microbatch]
            if self.free:
                width = max(len(y) for _, y, _ in batch)
                inputs = self.inputs([x + y for x, y, _ in batch])
                logits = self.model(**inputs, use_cache=False, logits_to_keep=width + 1).logits
                logits = logits[:, :-1].float() / self.temperature
                labels = inputs.input_ids[:, -width:]
                logp = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                chosen = torch.stack([p[-len(y):].sum() for p, (_, y, _) in zip(logp, batch)])
            else:
                logits = self.tactic_logits([x for x, _, _ in batch])
                labels = torch.tensor([y for _, y, _ in batch], device=logits.device)
                chosen = logits.log_softmax(-1).gather(1, labels).squeeze(1)
            weights = torch.tensor([v for _, _, v in batch], device=logits.device)
            (-(chosen * weights).sum() / len(examples)).backward()
        if regularizer is not None:
            regularizer().backward()
        if checkpointed:
            self.model.eval()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        if norm.item() > 0:
            optimizer.step()
        return norm.item()


async def collect(engine, tasks, seed, cost):
    """Lockstep batching fixes RNG order independently of MuJoCo worker timing."""
    rng = random.Random(seed)
    envs = [TabletopEnv(t) for t in tasks]
    initial = await asyncio.gather(*(e.reset() for e in envs))
    rows = [{'task': t.id, 'goal': t.goal, 'condition': t.info['difficulty'], 'initial': o.text,
             'turns': [], 'reward': 0., 'ticks': 0} for t, o in zip(tasks, initial)]
    return await continue_batch(engine, envs, rows, rng, cost)


async def continue_batch(engine, envs, rows, rng, cost, *, roots=None):
    """Resume independent worlds. Optional root interventions are not policy samples."""
    active = list(range(len(envs)))
    start_ticks = [env.physics_steps for env in envs]
    while active:
        sample_seed = rng.getrandbits(63)
        actions, prompts, observations = {}, {}, {}
        for i in active:
            row = rows[i]
            if roots is not None:
                actions[i] = roots[i]
                continue
            if not engine.free:
                text = row['turns'][-1]['observation'] if row['turns'] else row['initial']
                obs = observations[i] = _parse_last_obs(text)
                if not obs.is_decision:
                    actions[i] = (_format_tool_call('place', obs.target) if obs.holding
                                  else _format_tool_call('pick', obs.block))
                    continue
            prompts[i] = engine.prompt(row, envs[i].tool_docs)
            if len(prompts[i]) + (MAX_XML if engine.free else 1) > CONTEXT:
                raise ValueError('Prompt would exceed the reserved token budget')
        outputs = {}
        if prompts:
            outputs = dict(zip(prompts, engine.sample(list(prompts.values()), sample_seed), strict=True))
        for i, y in outputs.items():
            if engine.free:
                actions[i] = engine.tokenizer.decode(y, skip_special_tokens=True)
            else:
                actions[i] = (_format_tool_call('locate') if y[0]
                              else _format_tool_call('pick', observations[i].block))
            cost.prompt += len(prompts[i])
            cost.sampled += len(y)
        progress = {i: envs[i].progress for i in active}
        tools = {i: parse_tool_call(actions[i]) for i in active}
        for i, tool in tools.items():
            if tool is not None and tool.raw != actions[i].strip():
                tools[i] = None
        results = await asyncio.gather(*(envs[i].step(tools[i]) for i in active))
        pending = []
        for i, result in zip(active, results, strict=True):
            env, row = envs[i], rows[i]
            cost.calls += 1
            ticks = env.physics_steps - start_ticks[i]
            cost.ticks += ticks - row['ticks']
            row['ticks'], row['reward'] = ticks, result.reward
            row['turns'].append({'action': actions[i], 'observation': result.text,
                                 'delta': env.progress - progress[i], 'ticks': ticks,
                                 'parsed': tools[i] is not None, 'prompt_ids': prompts.get(i, []),
                                 'sample': outputs.get(i, []), 'sample_seed': sample_seed})
            if not result.done:
                pending.append(i)
        active = pending
        roots = None
    return rows


async def evaluate(engine, tasks, seed, stream, phase, *, progress=False):
    cost = Cost()
    rows = []
    for start in range(0, len(tasks), 8):
        batch = await collect(engine, tasks[start:start + 8], f'eval:{seed}:{start}', cost)
        for row in batch:
            stream.write(json.dumps({'phase': phase, **row}, allow_nan=False) + '\n')
            # Discard token histories once durably represented in the log.
            rows.append({'condition': row['condition'], 'reward': row['reward']})
        if progress:
            print('CF_EVAL', phase, len(rows), len(tasks), flush=True)
    return {**summarize(rows), 'cost': asdict(cost)}


async def experiment(args, engine, optimizer, stream):
    names = (*TRAIN, *HISTORY)
    if args.method == 'full_outcome':
        names = tuple(FULL_START.get(c, c) for c in names)
    pool = [make_scene(2 * (args.seed + i), c) for i in range(2) for c in names]
    test = [make_scene(2 * (args.seed + i) + 1, c) for i in range(args.scenes) for c in TEST]
    turn = args.method.endswith('_turn')
    sampler = FailureReplay(pool, GROUP, 'turn_grpo' if turn else 'grpo', args.seed,
                            adaptive=args.method.startswith('adaptive_'))
    cost = Cost(sum(t.info['prefix_ticks'] for t in pool), sum(t.info['prefix_calls'] for t in pool))
    reserve = BATCH * GROUP * max(t.max_steps for t in pool)
    if not cost.fits(args, reserve):
        raise ValueError('Budget cannot cover setup and one complete training batch')
    report = {'prefix': asdict(cost), 'before': await evaluate(engine, test, args.seed, stream, 'before'),
              'steps': [], 'pool': [t.id for t in pool], 'test': [t.id for t in test]}
    print('base', report['before'], flush=True)
    if args.sft_epochs:
        from scripts.qwen_warmstart import warmstart

        report['sft'] = await warmstart(engine, pool, args, stream)
        print('sft_eval', flush=True)
        report['warm'] = await evaluate(engine, test, args.seed, stream, 'warm')
        print('warm', report['warm'], flush=True)
    evaluation_temperature = engine.temperature
    if args.explore_temperature is not None:
        # Both sampling and backward use the tempered categorical distribution.
        engine.temperature = args.explore_temperature
    for step in range(1, args.steps + 1):
        if not cost.fits(args, reserve):
            break
        batch = sampler.draw(BATCH)
        rows = await collect(engine, [t for t in batch for _ in range(GROUP)],
                             f'train:{args.seed}:{step}', cost)
        examples, valid, mixed = [], 0, 0
        for i, task in enumerate(batch):
            group = rows[i * GROUP:(i + 1) * GROUP]
            rewards = [r['reward'] for r in group]
            mixed += max(rewards) != min(rewards)
            n = len(examples)
            for r, values in zip(group, credit(group, turn), strict=True):
                for action, v in zip(r['turns'], values, strict=True):
                    action['credit'] = v
                    if action['sample'] and v:
                        examples.append((action['prompt_ids'], action['sample'], v))
                stream.write(json.dumps({'phase': 'train', 'step': step, **r}, allow_nan=False) + '\n')
            valid += len(examples) > n
            sampler.record(task.id, rewards, sum(r['ticks'] for r in group), len(examples) > n)
        metrics = {'step': step, 'tasks': [t.id for t in batch], 'valid_groups': valid,
                   'mixed_groups': mixed, 'reward': mean(r['reward'] for r in rows),
                   'decisions': len(examples), 'cost': asdict(cost),
                   'grad_norm': engine.update(optimizer, examples)}
        report['steps'].append(metrics)
        print(json.dumps(metrics), flush=True)
    engine.temperature = evaluation_temperature
    print('final_eval', flush=True)
    report['after'] = await evaluate(engine, test, args.seed, stream, 'after')
    report['updates'] = sum((s['grad_norm'] or 0) > 0 for s in report['steps'])
    report['cost'] = asdict(cost)
    print('final', report['after'], flush=True)
    return report


def main():
    import gzip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen3-1.7B')
    parser.add_argument('--method', choices=METHODS, default='adaptive_turn')
    parser.add_argument('--free', action='store_true', help='Generate XML and coordinates at every turn')
    parser.add_argument('--low-memory', action='store_true',
                        help='Checkpoint decoder activations and accumulate one decision at a time')
    parser.add_argument('--branch', choices=('turn', 'sampled', 'uniform', 'value'),
                        help='Matched decision-point experiment: sampled or counterfactual roots')
    from scripts.preserve import ARMS as PRESERVE_ARMS
    parser.add_argument('--preserve', choices=PRESERVE_ARMS,
                        help='Factorial CF-RUA experiment; requires --branch value')
    parser.add_argument('--tick-penalty', type=float, default=0.05, help='Utility penalty per 1000 suffix ticks')
    parser.add_argument('--nf4', action='store_true', help='Frozen NF4 backbone with double quantization')
    parser.add_argument('--explore-temperature', type=float, help='Training-only temperature for A/B decisions')
    parser.add_argument('--sft-epochs', type=int, default=0, help='Warm start XML generation on successful demos')
    parser.add_argument('--steps', type=int, default=24)
    parser.add_argument('--scenes', type=int, default=8)
    parser.add_argument('--seed', type=int, default=11768)
    parser.add_argument('--ticks', type=int, default=120000)
    parser.add_argument('--calls', type=int, default=800)
    parser.add_argument('--tokens', type=int, default=180000)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if min(args.steps, args.scenes) < 1 or args.output.exists():
        parser.error('Provide positive steps/scenes and an unused output path')
    if args.preserve and args.branch != 'value':
        parser.error('--preserve requires --branch value')
    if args.branch and (args.free or args.method != 'adaptive_turn' or not 0 <= args.tick_penalty < 1):
        parser.error('Branch mode replaces --method, requires A/B tactics and 0 <= tick penalty < 1')
    if args.sft_epochs < 0 or (args.sft_epochs and not args.free):
        parser.error('Positive SFT epochs require free XML generation')
    if args.explore_temperature is not None and (args.free or not 0 < args.explore_temperature <= 20):
        parser.error('Exploration temperature must be in (0, 20] and requires A/B decisions')
    import torch
    import peft
    import transformers
    import mujoco

    torch.manual_seed(args.seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, padding_side='left')
    # Turing can allocate bfloat16 tensors but lacks native BF16 arithmetic.
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    loading = {}
    if args.nf4:
        import bitsandbytes as bnb
        loading['quantization_config'] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    base = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map={'': 0}, attn_implementation='sdpa', **loading)
    if args.nf4 and not getattr(base, 'is_loaded_in_4bit', False):
        raise RuntimeError('NF4 model was not loaded')
    cfg = peft.LoraConfig(task_type='CAUSAL_LM', r=16, lora_alpha=32, lora_dropout=0,
                          target_modules=['q_proj', 'v_proj'])
    model = peft.get_peft_model(base, cfg).eval()
    if args.low_memory:
        if getattr(base.config, 'attention_dropout', 0):
            raise ValueError('Checkpointed updates require zero attention dropout')
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if args.nf4:
        for name, param in model.named_parameters():
            if param.requires_grad and ('lora_' not in name or param.dtype != torch.float32):
                raise RuntimeError(f'Expected only FP32 trainable adapters: {name}')
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
    engine = Qwen(model, tokenizer, args.free)
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with gzip.open(args.output / 'episodes.jsonl.gz', 'xt', compresslevel=3) as stream:
        if args.branch:
            from scripts.branch_tabletop import train_branches
            report = asyncio.run(train_branches(args, engine, optimizer, stream))
        else:
            report = asyncio.run(experiment(args, engine, optimizer, stream))
    report.update(config={k: v for k, v in vars(args).items() if k != 'output'},
                  bitsandbytes=bnb.__version__ if args.nf4 else None, compute_dtype=str(dtype),
                  revision=base.config._commit_hash, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                  mujoco=mujoco.__version__, seconds=time.monotonic() - start,
                  peak_bytes=torch.cuda.max_memory_allocated(), trainable=model.get_nb_trainable_parameters()[0],
                  temperature=engine.temperature, lr=optimizer.param_groups[0]['lr'], group_size=GROUP)
    # Degenerate runs remain in the denominator. Never label an unchanged adapter trained.
    if report['updates'] or args.sft_epochs:
        model.save_pretrained(args.output, safe_serialization=True)
    if engine.memory is not None:
        (args.output / 'cue_memory.json').write_text(json.dumps(engine.memory.state(), indent=2, allow_nan=False))
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
