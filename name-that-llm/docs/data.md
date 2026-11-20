# Data and splits

## Files in `data/` (from Kaggle; gitignored, each teammate downloads them)

| File | Contents |
|---|---|
| `train.csv` | `id`, `prompt_id`, `text`, `model`: 2,699 labeled passages, 150 prompts, 18 models |
| `test.csv` | `id`, `text`: a 3-row public sample. The real ~4,000-row test set only exists in Kaggle's hidden rerun. |
| `sample_submission.parquet` | `id`, `model`: submission format |

Download: `kaggle competitions download -c name-that-llm -p data` (then unzip),
or from the competition's Data tab.

## Splits (`configs/splits.csv`, committed)

| Split | Prompts | Passages | Use |
|---|---|---|---|
| `holdout` | 30 | 540 | Final evaluation **once**, Dec 1 (`src/holdout.py --confirm`). Never for training or tuning before then. |
| folds `0`–`4` | 24 each (120) | 2,159 | 5-fold grouped CV for every experiment |

Made by `python -m src.make_splits` (seed 42): holdout = 30 random prompts;
folds = scikit-learn `GroupKFold(5)` over the remaining prompts. Every fold
contains all 18 models. Any model trained elsewhere (Colab, SCC, Kaggle) must
use this file so all results are on identical splits.
