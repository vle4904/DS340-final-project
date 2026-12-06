# notebooks/

Notebooks are for looking at results, not for core logic: they import from
`src/` and read from `results/`. If a cell grows into reusable code, move it
into `src/`.

| Notebook | Purpose |
|---|---|
| `01_eda_audit_joyce.ipynb` | Joyce's data audit: structure, label and prompt coverage, passage length. |
| `01_eda_vincent.ipynb` | Vincent's EDA: typography, word choice, length variance, prompt clustering, why rows must be split by prompt. |
| `02_cv_error_analysis.ipynb` | Results and error analysis. Sections 1–7: all logged experiments, per-model recall, confusion matrix, lab view, accuracy by length, effect of external data. Section 8: DeBERTa and the nested blend. Section 9: Joyce's Model 1.0. |
| `03_deberta_kaggle.ipynb` | DeBERTa-v3-small fine-tuning on Kaggle (T4 GPU) using the fold files from `src.export_folds`; its out-of-fold predictions are logged with `src.log_oof`. |
| `04_kaggle_submission.ipynb` | Kaggle submission: trains the final model on all official prompts + the external pool inside Kaggle (offline, CPU) and writes `submission.parquet`. See the README's Kaggle section. |

Joyce's model notebooks (Colab) are in `../ds340_name_that_llm_model_training_joyce/`; Section 9 of
`02_cv_error_analysis.ipynb` compares them with the models here.
