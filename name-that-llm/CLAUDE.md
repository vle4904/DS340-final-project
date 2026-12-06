# Name That LLM: DS340 final project

18-class authorship attribution (which LLM wrote a passage) for Kaggle's
Name That LLM competition. Team: Vincent Le, Joyce Xu. Metric: balanced
accuracy on prompts never seen in training. Due 12/8 (paper + code); talk
12/8 9:30 AM, slides due 12/7. Current scope: official data plus one external file, the nlm-matched-clean pool
(`nlm_pool_v2.parquet`; see `docs/data.md`). The other 4 downloaded sets are not used.
External rows go only into the training part of each fold.

## Commands (Windows PowerShell, run from repo root, venv active)
- Activate: `.\.venv\Scripts\Activate.ps1`
- Tests: `python -m pytest -q`
- Experiment: `python -m src.run_cv configs/experiments/<name>.yaml --note "<hypothesis>"`
- Submission file: `python -m src.predict configs/experiments/<name>.yaml`
- Results/figures: `notebooks/02_cv_error_analysis.ipynb`

## Evaluation rules (never break these)
- IMPORTANT: Never train, tune, select or evaluate on holdout prompts. Only
  `src/holdout.py --confirm` touched them; it was run once on Dec 4. Never run it again.
- Never edit `configs/splits.csv`. Every model, including ones trained on
  Colab/Kaggle, uses its folds.
- Fit every vectorizer, scaler, clustering step and blend weight inside the
  training part of each fold. Blend/stack only on out-of-fold predictions.
- Report balanced accuracy as mean ± std over the 5 folds. Fold std is ~0.01–0.03:
  call a difference real only if it beats that or improves most folds (paired).

## Experiment workflow
- One new config per experiment (copy `configs/experiments/_template.yaml`),
  change one thing, comment what and why at the top. Don't overwrite old configs.
- Every real run goes in `results/experiments.csv` (don't use `--no-log` unless asked).
- Reusable logic goes in `src/`; notebooks only import and plot.
- After changing `src/` or a training notebook, run the tests and use the
  `leakage-reviewer` subagent before reporting results.

## Academic integrity (course requirement)
- Public Kaggle notebooks: ideas only, never copy their code. Record every
  adopted idea in `docs/citations.md`.
- Any file or function you write or substantially change gets a comment at the
  top: `# AI-assisted: drafted with Claude (Anthropic); reviewed by <teammate>.`
- Explain design choices so we can defend them in the paper; for non-trivial
  changes, propose a plan before implementing.

## Kaggle submission constraints (for later)
Offline (no internet), 2×T4 GPUs (fp16, no bf16), under 9 hours. Model weights
are uploaded as a Kaggle dataset; they live in `models/` locally (gitignored).

## Where things are
- Course requirements, rubric, dates: `docs/guidelines/`
- Our proposal (experiments we promised): `docs/proposal.md`
- EDA findings, public-notebook notes: `docs/eda_findings.md`, `docs/public_notebooks.md`
- Joyce's Model 1.0 (Colab; same splits): `ds340_name_that_llm_model_training_joyce/`, loaded by `src/joyce_results.py`
- Data and split definition: `docs/data.md`. `data/` is read-only; never commit data.

## When compacting
Keep: the current experiment's config name, its latest ba_mean ± ba_std,
files changed this session, and any open TODOs.
