# Name That LLM: DS340 Final Project

Vincent Le, Juezhen (Joyce) Xu · Boston University, Fall 2026

Which of 18 frontier language models wrote a passage? 18-class authorship
attribution for Kaggle's [Name That LLM](https://www.kaggle.com/competitions/name-that-llm)
competition, evaluated with balanced accuracy on prompts the model has never seen.

**Start here:** [`docs/project_summary.pdf`](name-that-llm/docs/project_summary.pdf) summarizes the project:
EDA, evaluation setup, models, external data, results, holdout, error analysis and limitations.
The final paper is [`docs/DS340 Final Project Paper.pdf`](<name-that-llm/docs/DS340 Final Project Paper.pdf>)
(Word version: `docs/DS340 Final Project Paper.docx`); its figures are saved by Section 10 of
`notebooks/02_cv_error_analysis.ipynb` into `results/figures/`. Presentation slides:
[`docs/DS340 - Name That LLM - Vincent&Joyce.pptx`](<name-that-llm/docs/DS340 - Name That LLM - Vincent&Joyce.pptx>).

## Setup (Windows PowerShell)

The project lives in [`name-that-llm/`](name-that-llm/). All paths and commands below are
relative to that folder, so `cd` into it first.

```powershell
cd name-that-llm
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# put train.csv, test.csv, sample_submission.parquet in data/
# put the external pool in data/nlm-matched-clean/nlm_pool_v2.parquet  (see docs/data.md)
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
| `python -m src.export_folds <config>` | Write per-fold train/validation files for training a model on Kaggle/Colab |
| `python -m src.log_oof <config> <oof.npz> --note "..."` | Check and log out-of-fold predictions trained elsewhere (e.g. DeBERTa) |
| `python -m src.run_blend configs/experiments/blend_ngram_deberta_ext.yaml` | Blend saved OOF predictions; weights chosen per fold on the other folds |
| `python -m src.joyce_results` | Check Joyce's Colab runs against our splits and score them (`--log` was run once) |
| `python -m src.holdout <configs...> --confirm` | Score the 30 held-out prompts. **Run once on Dec 4; never run again.** |
| `python -m src.make_splits` | (Already done.) Creates `configs/splits.csv`; refuses to overwrite. |

## Kaggle submission

The competition is scored by rerunning a notebook offline on the hidden test set.
[`notebooks/04_kaggle_submission.ipynb`](name-that-llm/notebooks/04_kaggle_submission.ipynb) trains the final model
(four views + style + SVC with the external pool) inside Kaggle on CPU and writes `submission.parquet`.
For this final fit it trains on **all 150 official prompts** (`--include-holdout`): the holdout had already
been scored once (Dec 4), so the reported CV and holdout numbers are unaffected.

1. Build the code bundle (from `name-that-llm/`):
   `tar -a -c -f exports/kaggle_code.zip --exclude __pycache__ src configs`
   (Windows' built-in `tar`; avoid PowerShell's `Compress-Archive`, which writes backslashes into zip paths).
2. Upload `exports/kaggle_code.zip` to Kaggle as a new private dataset (for example `ntl-code`).
3. On the competition page: Code → New Notebook → File → Import Notebook → `04_kaggle_submission.ipynb`.
4. Add inputs: the competition data, `dhruvtibarewal/nlm-matched-clean` (version 2) and your `ntl-code`
   dataset. Settings: Internet off, Accelerator None.
5. Save Version → Save & Run All; check that the output has `submission.parquet`, then Submit.

**Result (Dec 6): public leaderboard balanced accuracy 0.418.** The public score covers part of the
~4,000 hidden passages, on prompts from outside the 150 training prompts.

## Layout

Folders inside `name-that-llm/`:

| Folder | Role |
|---|---|
| `data/` | Kaggle files. Read-only inputs, not committed. |
| `configs/` | `splits.csv` (fixed holdout + folds) and one YAML per experiment |
| `src/` | All reusable code: data loading, features, models, CV, blending, prediction |
| `tests/` | Checks the agent and we can run (`python -m pytest -q`) |
| `notebooks/` | EDA and analysis; imports from `src/` |
| `ds340_name_that_llm_model_training_joyce/` | Joyce's Model 1.0 (Colab): family-routed LR, BERT-tiny comparison, external-data run; see its README |
| `results/` | `experiments.csv` log, figures; OOF and submissions (not committed) |
| `models/` | Trained weights (not committed) |
| `docs/` | Project summary PDF, proposal, data notes, EDA findings, public-notebook notes, citations, course guidelines |
| `.claude/` | Claude Code skill (`/run-experiment`) and `leakage-reviewer` subagent |

## Results

5-fold CV grouped by prompt on 120 dev prompts (2,159 passages); mean ± std over folds.
Full log: `results/experiments.csv`. "Ext" = official data plus the external pool, added to the
training part of each fold only, after a per-fold topic filter (`src/external.py`).

| Experiment | Balanced accuracy | Lab accuracy |
|---|---|---|
| majority (floor) | 0.056 | 0.28 |
| style features only (21 rates) + LR | 0.276 ± 0.034 | 0.60 |
| char 3–5 + LR | 0.307 ± 0.024 | 0.65 |
| word 1–2 + LR | 0.308 ± 0.017 | 0.69 |
| char + word + LR | 0.334 ± 0.017 | 0.70 |
| four views (char, word, shape, function) + SVC | 0.355 ± 0.013 | 0.69 |
| four views + LR | 0.367 ± 0.012 | 0.71 |
| four views + style + SVC | 0.379 ± 0.012 | 0.69 |
| **four views + style + SVC, ext** (final model) | **0.443 ± 0.014** | 0.74 |
| same, stricter topic filter | 0.439 ± 0.018 | 0.74 |
| DeBERTa-v3-small, official only | 0.166 ± 0.012 | 0.55 |
| DeBERTa-v3-small, ext | 0.337 ± 0.021 | 0.74 |
| blend: final model + DeBERTa ext (nested weights) | 0.447 ± 0.011 | 0.76 |
| *Joyce:* n-grams + style, LR, flat | 0.351 ± 0.026 | 0.68 |
| *Joyce:* n-grams + style, LR, soft family routing | 0.343 ± 0.030 | 0.72 |
| *Joyce:* same, flat, + external data¹ | 0.428 ± 0.033 | 0.74 |
| *Joyce:* same, soft routing, + external data¹ | 0.436 ± 0.026 | 0.75 |
| *Joyce:* BERT-tiny full fine-tune, official only | 0.213 ± 0.010 | |

The blend's +0.005 is within fold noise (better on 3 of 5 folds), so we report it as a tie and keep
the single n-gram model as the final model.

¹ Joyce's external run used `nlm_matched_clean.parquet` (24,443 rows) without the per-fold topic
filter; see `ds340_name_that_llm_model_training_joyce/README.md`.

**Holdout** (30 prompts, 540 passages, never used before; scored once on Dec 4,
`results/holdout_log.csv`):

| Model | Balanced accuracy | Lab accuracy |
|---|---|---|
| four views + style + SVC | 0.385 | 0.68 |
| four views + style + SVC, ext | **0.461** | 0.73 |

The same model, trained on all 150 prompts, scores **0.418** on Kaggle's public leaderboard (Dec 6;
see *Kaggle submission*).

Joyce scored her own models on the same holdout in her notebooks (routes chosen on dev folds first):
flat 0.356, soft 0.387; with external data flat 0.420, soft 0.430.
