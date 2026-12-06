<!-- AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le. -->
# Joyce's model training (Model 1.0)

By Juezhen (Joyce) Xu. Trained in Google Colab, on **the same prompt-grouped folds and 30-prompt
holdout as the rest of the repo** (`configs/splits.csv`; checked passage by passage in
`src/joyce_results.py` and `tests/test_joyce_results.py`). Each subfolder has its own run instructions.

| Folder | What it is |
|---|---|
| `Model 1.0/` | Official data only. Char 3–5 + word 1–2 TF-IDF with and without 21 style features; LR or LinearSVC; four ways to pick the answer (below). Also a BERT-tiny comparison: frozen encoder, full fine-tuning and LoRA. Notebook, README and results (`DS340_Models_and_Results_joyce/`). |
| `Model 1.0 with external data/` | The two chosen Model 1.0 routes retrained with 24,443 external passages (`nlm_matched_clean.parquet`). Notebook, README, data note and results (`DS340_joyce_external_results/`: `control/` = official only, `augmented/` = with external data). |
| `EDA/` | Her survey of five public Kaggle approaches (docx; summarized in `docs/public_notebooks.md`). Her EDA notebook is `notebooks/01_eda_audit_joyce.ipynb`. |

**Routes.** *Flat*: one 18-way classifier. *Hard*: a family gate (gpt, gemini, claude, qwen, glm, kimi)
picks the lab, then that lab's expert picks the model. *Soft*: P(lab) × P(model | lab) over all
18 models, so a confident expert can override a weak gate. *Oracle*: the expert of the true lab
(a diagnostic ceiling, not a model).

## Results (5-fold CV on 120 dev prompts, mean ± std over folds)

| Run (logged name in `results/experiments.csv`) | Balanced accuracy | Lab accuracy |
|---|---|---|
| style + n-grams, LR, flat (`joyce_lr_flat`) | 0.351 ± 0.026 | 0.69 |
| style + n-grams, LR, soft (`joyce_lr_soft`) | 0.343 ± 0.030 | 0.72 |
| + external data, flat (`joyce_ext_lr_flat`) | 0.428 ± 0.033 | 0.74 |
| + external data, soft (`joyce_ext_lr_soft`) | 0.436 ± 0.026 | 0.75 |
| BERT-tiny full fine-tune, flat (official only) | 0.213 ± 0.010 | |
| BERT-tiny LoRA / frozen, flat | 0.174 / 0.124 | |

Holdout (30 prompts, 540 passages), scored by Joyce in her notebooks after choosing routes on the
dev folds: official only flat 0.356, soft 0.387; with external data flat 0.420, soft 0.430.

For comparison, the repo's main models on the same folds: four views + style + SVC 0.379 ± 0.012
(official only) and 0.443 ± 0.014 with the filtered external pool; holdout 0.385 and 0.461.

## Caveats

- **External data differs from the main pipeline.** Joyce used `nlm_matched_clean.parquet` (24,443 rows,
  an earlier version of the pool) deduplicated against train, but **without the per-fold topic filter**
  of `src/external.py`. External passages may share prompts with a validation fold, so her external CV
  scores may be slightly optimistic. Reported as-is.
- **Holdout.** Her holdout numbers come from her own scoring, separate from the repo's single Dec 4
  holdout run (`results/holdout_log.csv`). Routes were frozen on dev scores before scoring it.

## Not in git

Model weights (`*.joblib`, 47–102 MB), the external parquet files, the competition data and the
result zips are kept out of the repo. The competition data comes from the
[Kaggle competition page](https://www.kaggle.com/competitions/name-that-llm/data) and the external file from
[nlm-matched-clean](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean/versions/2); the model
zips are linked in each subfolder's README. For this public repo, the data links in Joyce's notebooks and
READMEs were changed to point to Kaggle instead of copies of the data; nothing else in her files was changed.
