# Archived course materials

This directory preserves the CMU 11-768 ScottyRL course materials that RUA-RL
was forked from. They are kept for attribution and reference and are **not part
of the RUA-RL method, the reported experiments, or the current package entry
points**.

- `ASSIGNMENT.md`: original course handout.
- `skyrl_tinker_modal/`: original Modal/SkyRL service launchers.
- `configs/`: Number Search and TextCraft-Synth assignment configs.
- `data/`: original Number Search and TextCraft-Synth splits and recipe book.
- `envs/`: original Number Search and TextCraft-Synth environments.
- `scripts/`: original checkpoint export, evaluation, and course submission utilities,
  plus `train_async.py`, the course-stage asynchronous GRPO entry point.
- `train/async_grpo.py`: course-stage asynchronous GRPO trainer. It is archived
  because RUA-RL's main method uses synchronous counterfactual batches; see
  `docs/design-decisions.md`.
- `tests/test_envs.py`: original course environment tests.
- `assets/scottyrl-logo.webp`: upstream ScottyRL mascot.

Original framework authors: Apurva Gandhi, Aditya Soni and Demi Wang, with
feedback from the 11-768 course staff.

These archived files still contain references to the original course paths and
imports; move the paths back or adapt them if you need to run the old exercises.
