---
name: run-experiment
description: Run one grouped-CV experiment from a config, log it, and compare it with earlier runs. Use when asked to try, test or evaluate a feature, model or setting.
---

# Run an experiment

Argument: a config path, or a description of the change to make ($ARGUMENTS).

1. If given a description rather than a config path, copy
   `configs/experiments/_template.yaml` (or the closest existing config) to a
   new file with a new, descriptive `name`, and change only what the experiment
   tests. Add a comment at the top saying what changed and why.
2. Run `python -m src.run_cv <config> --note "<one-line hypothesis>"`.
   Never pass `--no-log` unless asked: every real run belongs in the log.
3. Read `results/experiments.csv` and report a short table of:
   this run vs. the best previous run vs. the run it modifies
   (ba_mean ± ba_std, lab_acc, seconds).
4. Judge the difference honestly. Fold-to-fold std is ~0.02, so a change
   smaller than about one std is a tie, not an improvement. Say so.
5. Do not touch the holdout (`src/holdout.py`, `load_holdout`) and do not edit
   `configs/splits.csv`.
6. Suggest at most one next experiment, with a reason.
