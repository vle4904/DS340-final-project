# Name That LLM: DS340 Final Project

Vincent Le, Juezhen (Joyce) Xu · Boston University, Fall 2026

Which of 18 frontier language models wrote a passage? 18-class authorship
attribution for Kaggle's [Name That LLM](https://www.kaggle.com/competitions/name-that-llm)
competition, evaluated with balanced accuracy on prompts the model has never seen.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# put train.csv, test.csv, sample_submission.parquet in data/  (see docs/data.md)
python -m pytest -q          # checks the splits can't leak
```

## Run an experiment

```powershell
python -m src.run_cv configs/experiments/four_view_svc.yaml --note "what I'm testing"
```

This runs 5-fold CV grouped by prompt, appends one row to
`results/experiments.csv`, and saves out-of-fold probabilities to
`results/oof/<name>.npz`. Then open `notebooks/02_cv_error_analysis.ipynb`.

New experiment: copy `configs/experiments/_template.yaml`, give it a new
`name`, change one thing.

Other commands:

| Command | What it does |
|---|---|
| `python -m src.predict <config>` | Fit on dev prompts, write `results/submissions/<name>.parquet` |
| `python -m src.holdout <configs...> --confirm` | Score the 30 held-out prompts. **Once, on Dec 1.** |
| `python -m src.make_splits` | (Already done.) Creates `configs/splits.csv`; refuses to overwrite. |

## Layout

| Folder | Role |
|---|---|
| `data/` | Kaggle files. Read-only inputs, not committed. |
| `configs/` | `splits.csv` (fixed holdout + folds) and one YAML per experiment |
| `src/` | All reusable code: data loading, features, models, CV, blending, prediction |
| `tests/` | Checks the agent and we can run (`python -m pytest -q`) |
| `notebooks/` | EDA and analysis; imports from `src/` |
| `results/` | `experiments.csv` log, figures; OOF and submissions (not committed) |
| `models/` | Trained weights (not committed) |
| `docs/` | Proposal, EDA findings, notes on public notebooks, citations, course guidelines |
| `.claude/` | Claude Code skill (`/run-experiment`) and `leakage-reviewer` subagent |

## Current results

Official training data only. 5-fold CV grouped by prompt on 120 dev prompts
(full log: `results/experiments.csv`).

| Experiment | Balanced accuracy | Lab accuracy |
|---|---|---|
| majority (floor) | 0.056 | 0.28 |
| style features only (21 rates) + LR | 0.276 ± 0.034 | 0.60 |
| char 3–5 + LR | 0.307 ± 0.024 | 0.65 |
| word 1–2 + LR | 0.308 ± 0.017 | 0.69 |
| char + word + LR | 0.334 ± 0.017 | 0.70 |
| four views (char, word, shape, function) + SVC | 0.355 ± 0.013 | 0.69 |
| four views + LR | 0.367 ± 0.012 | 0.71 |
| **four views + style + SVC** | **0.379 ± 0.012** | 0.69 |
