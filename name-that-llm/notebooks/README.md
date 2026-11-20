# notebooks/

Notebooks are for looking at results, not for core logic: they import from
`src/` and read from `results/`. If a cell grows into reusable code, move it
into `src/`.

| Notebook | Purpose |
|---|---|
| `01_eda_*.ipynb` | Put Vincent's and Joyce's EDA notebooks here (e.g. `01_eda_audit_joyce.ipynb`, `01_eda_style_vincent.ipynb`). |
| `02_cv_error_analysis.ipynb` | Compares all logged experiments; per-model recall, confusion matrix, lab view and accuracy by length for one run. |
| `03_...` | Next: DeBERTa fine-tuning (Colab/Kaggle), using `configs/splits.csv`. |
| `submission.ipynb` (later) | The Kaggle submission notebook: offline, 2×T4, under 9 hours. |

Number new notebooks in the order they were created.
