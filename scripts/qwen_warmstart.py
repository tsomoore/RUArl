"""On-policy training starts only: distill successful sensor-only demonstrations."""

import json
import random

from scottyrl.agents.xml_tool_call import parse_tool_call
from scottyrl.envs.tabletop import TabletopEnv
from scottyrl.tabletop_policy import _format_tool_call, _parse_last_obs


def expert(initial, observation):
    if observation.holding:
        return _format_tool_call('place', observation.target)
    if observation.status in ('empty', 'occluded', 'released') or (
            observation.status == 'next' and initial != 'bright_light'):
        return _format_tool_call('locate')
    return _format_tool_call('pick', observation.block)


async def demonstration(task):
    env = TabletopEnv(task)
    first = (await env.reset()).text
    initial = _parse_last_obs(first).status
    row = dict(task=task.id, condition=task.info['difficulty'], initial=first, goal=task.goal, turns=[])
    text = first
    while True:
        action = expert(initial, _parse_last_obs(text))
        result = await env.step(parse_tool_call(action))
        row['turns'].append(dict(action=action, observation=result.text))
        if result.done:
            row.update(reward=result.reward, ticks=env.physics_steps)
            return row, env.tool_docs
        text = result.text


async def warmstart(engine, pool, args, stream):
    import torch

    examples = []
    stats = dict(attempts=len(pool), successes=0, calls=0, ticks=0, lr=1e-4, steps=[])
    for task in pool:
        row, docs = await demonstration(task)
        stats['ticks'] += row['ticks']
        stats['calls'] += len(row['turns'])
        stream.write(json.dumps({'phase': 'demo', **row}) + '\n')
        if not row['reward']:
            continue
        stats['successes'] += 1
        for i, turn in enumerate(row['turns']):
            prompt = engine.prompt({**row, 'turns': row['turns'][:i]}, docs)
            target = engine.tokenizer.encode(turn['action'], add_special_tokens=False)
            target.append(engine.tokenizer.eos_token_id)
            # The shared update sums label log-probs; normalize each demo action.
            examples.append((prompt, target, 1. / len(target)))
    if not examples:
        raise ValueError('No successful demonstrations in the training split')
    stats['actions'] = len(examples)
    stats['target_tokens'] = sum(len(y) for _, y, _ in examples) * args.sft_epochs
    rng = random.Random(f'sft:{args.seed}')
    optimizer = torch.optim.AdamW((p for p in engine.model.parameters() if p.requires_grad), lr=stats['lr'])
    original = engine.temperature
    engine.temperature = 1.0
    for epoch in range(args.sft_epochs):
        rng.shuffle(examples)
        for start in range(0, len(examples), 8):
            norm = engine.update(optimizer, examples[start:start + 8])
            step = {'sft_step': len(stats['steps']) + 1, 'epoch': epoch + 1, 'grad_norm': norm}
            stats['steps'].append(step)
            print(json.dumps(step), flush=True)
    engine.temperature = original
    if not any(s['grad_norm'] > 0 for s in stats['steps']):
        raise RuntimeError('No supervised gradient')
    engine.model.save_pretrained(args.output / 'sft', safe_serialization=True)
    return stats
