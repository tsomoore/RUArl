# Repository Guidelines

## Project Overview

RUA-RL studies failure recovery for tool-budgeted robot manipulation. The main
experiment trains a Qwen3-4B high-level policy to choose between `pick` using
cached coordinates and `locate`, while MuJoCo scripts handle motion. The
current package contains the tabletop environment, counterfactual branch
training, failure replay, normal-start KL retention, cue memory, evaluation, and
analysis scripts.

Important boundaries:

- The task is partially observable. The model sees only the goal, public
  observations, history and tool rules; simulator state and failure labels stay
  in the training-side verifier.
- Counterfactual suffixes estimate local root values. They do not provide a
  global unbiased policy gradient; replay changes the training distribution.
- Keep strong rules and negative results in reports. Do not treat the 4B policy
  as an end-to-end VLA or a real-robot result.

## Architecture & Data Flow

`scottyrl/envs/tabletop.py` generates tasks and exposes sensor-only tool calls;
`tabletop_physics.py` owns MuJoCo state and exact forks. `tabletop_qwen.py`
pairs CPU simulation with batched GPU inference. At a root, `branch_tabletop.py`
copies the frozen state into four worlds, forces two suffix continuations per
action, computes utility differences, and sends only root credit to the policy.
`scripts/preserve.py` adds normal-start reference KL and optional cue memory.
The main method is deliberately synchronous: all four suffixes at a root share
one frozen policy version. Async GRPO was removed from the active package for
that reason; see `docs/design-decisions.md`.

`scottyrl/agents`, `scottyrl/envs`, `scottyrl/train`, `scottyrl/types.py` and
`scottyrl/config.py` provide the generic agent/RL interfaces. The current
environment registry contains only `tabletop`.

## Development Commands

Run from the repository root:

```bash
uv sync --frozen --extra robot --python 3.12
uv run --frozen --extra robot pytest
uv run --frozen --extra robot python scripts/tabletop.py --runs 5 --scenes 8 --seed 11768
```

No lint, formatter or type-check command is configured. CUDA Qwen runs require
a separate environment with PyTorch, `transformers==4.57.6`, `peft==0.18.1`,
`mujoco==3.3.2` and `pyyaml`; see the README.

## Code Conventions & Common Patterns

- Use four spaces, typed dataclasses, `snake_case` functions and `PascalCase`
  classes. Keep public signatures stable; prefer private helpers.
- Align masks, logprobs and advantages at token index `j` with `tokens[j+1]`.
  Credit only sampled completions; split at prompt boundaries when extending.
- Keep simulator state, hidden failures and verifier information out of policy
  prompts. Count prefixes, suffixes, probes and reference anchors in budgets.
- Preserve exact state forks: independent worlds, consumed failure flags, cached
  coordinates, remaining calls and physics ticks.

## Important Files

- `scottyrl/envs/tabletop.py`, `scottyrl/envs/tabletop_physics.py`: task
  definitions, observations, physics and fork state.
- `scottyrl/train/counterfactual.py`, `scottyrl/train/replay.py`: local root
  advantages, replay priorities and budget accounting.
- `scripts/tabletop_qwen.py`, `scripts/branch_tabletop.py`,
  `scripts/preserve.py`: main Qwen experiments and diagnostics.
- `tests/test_tabletop*.py`, `tests/test_counterfactual.py`,
  `tests/test_preserve.py`, `tests/test_replay.py`: project checks.
- `docs/design-decisions.md`: why the counterfactual method is synchronous and
  which async components were archived.

## Archived Materials

`legacy/course/` contains the original CMU 11-768 ScottyRL course handout,
Number Search/TextCraft environments, Modal launchers and submission utilities.
The course-stage async GRPO trainer and entry point are archived there as well.
They are retained for attribution only and are not part of the current package.
