# RUA-RL: learning when to re-observe after a failed grasp

RUA-RL is a controlled study of failure recovery for tool-budgeted robot
manipulation. A Qwen3-4B policy chooses between **retrying at cached coordinates**
and **re-localizing** after a failed grasp, while a scripted executor handles
motion. The project asks a narrow post-training question:

> When tool calls are scarce and sensor feedback is unreliable, how should a
> language policy learn to recover without spending the budget needed by later
> subtasks?

The experiments use a headless MuJoCo tabletop with 14 conditions: single-block
misalignment, occlusion, glare, slip, displacement, and two-block tasks with
different matched histories. The reported results are in simulation, with a
two-action high-level policy and scripted low-level control; they are not a
trained VLA benchmark or a real-robot result.

## What is implemented

- **Tabletop environment:** sensor-only observations, quantized coordinates,
  consumed faults, two-block tasks, and exact state forks for counterfactual
  rollouts (`scottyrl/envs/tabletop.py`, `scottyrl/envs/tabletop_physics.py`).
- **Counterfactual root updates:** at the same frozen state and history, force
  both actions twice, estimate suffix utility, and train only the root choice
  with policy-weighted advantages (`scottyrl/train/counterfactual.py`,
  `scripts/branch_tabletop.py`).
- **Failure replay:** prioritize training starts by local improvement per
  simulator/inference budget (`scottyrl/train/replay.py`).
- **Normal-start retention and explicit cue memory:** reference KL on public
  normal starts and a small branch-return memory keyed by the initial public
  sensor status (`scripts/preserve.py`).
- **Evaluation and analysis:** paired seeds and geometries, separate history and
  transfer slices, history probes, and reproducible per-episode accounting.

## Why the main method is synchronous

RUA-RL deliberately does **not** use asynchronous GRPO in its main method. We
considered the upstream producer-consumer design, including versioned policy
snapshots, bounded queues, `max_staleness` dropping and importance-weighted
updates, and removed it from the active package for a counterfactual-training
reason:

- A root comparison forces four suffixes from one frozen physical state and one
  policy version: two continuations for retrying at cached coordinates and two
  for re-localizing. If sampling and updating overlap, suffixes can come from
  different policy versions, so the estimated gap
  $\widehat Q_{\text{locate}}-\widehat Q_{\text{pick}}$ also contains a
  policy-version change.
- Correcting that would require root-level off-policy weights. With only two
  suffixes per action, those weights would add substantial variance to the
  local estimand; the existing counterfactual objective and replay accounting
  are not derived for async stale data.
- The actual workload is small and tightly coupled: 24 updates, two roots per
  batch and four forced suffixes per root, running as one local FP16/PEFT
  training process with no separate rollout service. The queue, version and
  snapshot-copy overhead cannot provide a useful net benefit here, while
  paired seeds and lockstep MuJoCo batches are easier to keep reproducible.
- We therefore removed async-only configuration fields, the async trainer,
  its entry point and its tests from the active code path. The course-stage
  implementation is archived under [`legacy/course/`](legacy/course/) for
  provenance. `asyncio` remains in the environment and evaluation interfaces
  for I/O and concurrent MuJoCo worlds within a batch; it is not cross-version
  asynchronous RL.

See [`docs/design-decisions.md`](docs/design-decisions.md) for the full
decision record and the conditions under which asynchronous training would be
worth revisiting.

## Headline results

Final four-arm ablation on three paired training seeds (`47168`, `47268`,
`47368`), each evaluated on the same 240 main-task episodes (ten condition
classes):

| Policy | Main tasks | Recovery subset | History tasks | Transfer |
|---|---:|---:|---:|---:|
| Counterfactual baseline | 55.4% | 81.7% | 16.7% | 52.1% |
| + normal-start KL | 69.2% | 71.7% | 37.5% | 56.3% |
| + explicit history memory | 52.5% | 81.7% | 43.8% | 50.0% |
| Joint | **82.1%** | 80.8% | **85.4%** | **81.3%** |
| Guarded hand-written rule | 90.0% | 80.0% | 50.0% | 100% |

The main gain is concentrated in two-block tasks. The recovery subset does not
improve, and the learned policy still trails the hand-written rule on main and
transfer tasks. A key diagnostic is that the memory-only policy chooses the
correct re-localization in 23/24 vibration episodes but completes none, because
it spends an extra scan before the first block; the KL term preserves the
downstream budget. See the [technical report](https://blog-7pj.pages.dev/posts/rua-rl/)
and the [reproducible experiment package](https://blog-7pj.pages.dev/posts/rua-rl/experiments.zip).

## Quick start

CPU checks and the small tabletop policy:

```bash
uv sync --frozen --extra robot --python 3.12
uv run --frozen --extra robot pytest
uv run --frozen --extra robot python scripts/tabletop.py --runs 5 --scenes 8 --seed 11768
```

Qwen3 experiments need a CUDA environment with `torch`, `transformers==4.57.6`,
`peft==0.18.1`, `mujoco==3.3.2` and `pyyaml`:

```bash
python -m scripts.tabletop_qwen --model Qwen/Qwen3-4B --low-memory \
  --explore-temperature 6 --branch value --seed 47168 --output runs/rua_47168
```

The core RUA-RL scripts are `scripts/tabletop_qwen.py` (Qwen policy and
counterfactual training), `scripts/branch_tabletop.py` (paired branch
comparison), `scripts/preserve.py` (KL retention and cue memory), and
`scripts/audit_qwen.py` (archive verification). The `runs/` directory is
intentionally ignored by git because it contains raw experiment archives and
checkpoints.

## Repository layout

```text
scottyrl/
├── envs/tabletop.py, tabletop_physics.py   MuJoCo task and state forks
├── tabletop_policy.py                      scripted action baseline
├── train/counterfactual.py                 counterfactual root objective
├── train/replay.py                         budget-aware failure replay
├── agents/, policy.py, rollout.py          generic agent/RL interfaces
└── train/                                  synchronous GRPO and counterfactual primitives
scripts/
├── tabletop.py                             CPU paired recovery experiment
├── tabletop_qwen.py                        Qwen3-4B LoRA training/evaluation
├── branch_tabletop.py                      exact branch comparisons and probes
├── preserve.py                             normal-start KL and cue memory
├── audit_qwen.py, kaggle_cf.py             archive audit and Kaggle launcher
└── qwen_progress.py                        experiment progress viewer
tests/                                      tabletop, counterfactual, replay, KL and policy tests
configs/tabletop_turn_grpo.yaml             synchronous tabletop config example
docs/design-decisions.md                    design record for synchronous training
legacy/course/                              archived upstream course materials
```

## Upstream attribution

RUA-RL builds on the CMU 11-768 **ScottyRL** framework. The original course
handout, Modal/SkyRL launchers, Number Search and TextCraft-Synth environments,
and submission utilities are preserved under [`legacy/course/`](legacy/course/)
for provenance. They are not part of the RUA-RL method, the reported
experiments, or the current package entry points. The current package registers
only the tabletop environment.

The original framework authors are Apurva Gandhi, Aditya Soni and Demi Wang,
with feedback from the 11-768 course staff. This repository's RUA-RL extensions
add the tabletop environment, counterfactual branch training, failure replay,
normal-start retention, cue-conditioned history memory, and the paired analysis
scripts.
