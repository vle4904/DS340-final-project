<!-- Reviewed by Vincent Le. -->
# Model 1.0 (Juezhen (Joyce) Xu)

I trained these models in Google Colab on **the same prompt-grouped folds and 30-prompt holdout as the rest of the repo** (`configs/splits.csv`). `src/joyce_results.py` checks my predictions against those splits passage by passage. Each subfolder has its own run instructions.

| Folder | What it contains |
|---|---|
| `Model 1.0/` | Official data only. Character 3–5-gram and word 1–2-gram TF-IDF, with and without 38 style features; logistic regression (LR) or LinearSVC; four routes (below). Also a BERT-tiny comparison: frozen encoder, full fine-tuning and LoRA. Notebook, README and results (`DS340_Models_and_Results_joyce/`). |
| `Model 1.0 with external data/` | The two routes I selected, retrained with 24,443 external passages (`nlm_matched_clean.parquet`). Notebook, README, data note and results (`DS340_joyce_external_results/`: `control/` = official only, `augmented/` = with external data). |
| `EDA/` | My survey of five public Kaggle approaches (docx; summarized in `docs/public_notebooks.md`). My EDA notebook is `notebooks/01_eda_audit_joyce.ipynb`. |

**Routes.** *Flat*: one 18-way classifier. *Hard*: a family gate (gpt, gemini, claude, qwen, glm, kimi) picks the lab, then that lab's expert picks the model. *Soft*: P(lab) × P(model | lab) over all 18 models, so a confident expert can override a weak gate. *Oracle*: the true lab's expert, a diagnostic ceiling rather than a model.

## Results (5-fold CV on 120 dev prompts, mean ± std over folds)

| Run (logged name in `results/experiments.csv`) | Balanced accuracy | Lab accuracy |
|---|---|---|
| style + n-grams, LR, flat (`joyce_lr_flat`) | 0.351 ± 0.026 | 0.68 |
| style + n-grams, LR, soft (`joyce_lr_soft`) | 0.343 ± 0.030 | 0.72 |
| + external data, flat (`joyce_ext_lr_flat`) | 0.428 ± 0.033 | 0.74 |
| + external data, soft (`joyce_ext_lr_soft`) | 0.436 ± 0.026 | 0.75 |
| BERT-tiny full fine-tune, flat (official only) | 0.213 ± 0.010 | |
| BERT-tiny LoRA / frozen, flat | 0.174 / 0.124 | |

Holdout (30 prompts, 540 passages), which I scored in my notebooks after choosing the routes on the dev folds: official data only, flat 0.356 and soft 0.387; with external data, flat 0.420 and soft 0.430.

## Caveats

- **My external data differs from the main pipeline.** I used `nlm_matched_clean.parquet` (24,443 rows, an earlier version of the pool), deduplicated against the training set but **without the per-fold topic filter** in `src/external.py`. Some external passages may share prompts with a validation fold, so my external-data CV scores may be slightly optimistic.
- **Holdout.** I scored the holdout in my own notebooks, separately from the repo's single Dec 4 holdout run. I fixed the routes on dev-fold scores before scoring it.

## Not in this repo

Model weights (`*.joblib`), the parquet files, the competition data and the result zips are not in this repo. Download the competition data from the [Kaggle competition page](https://www.kaggle.com/competitions/name-that-llm/data) and the external data from [nlm-matched-clean](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean/versions/2). Each subfolder's README links its model ZIP on Google Drive.
