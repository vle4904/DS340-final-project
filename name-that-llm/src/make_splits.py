# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Create configs/splits.csv once: 30 holdout prompts + 5 grouped folds.

The file is committed to git so both teammates (and every model, including
DeBERTa on Kaggle/Colab) use identical splits.

    python -m src.make_splits           # refuses to overwrite
    python -m src.make_splits --force   # only if you really mean to change splits
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .data import SPLITS_PATH, load_train

SEED = 42
N_HOLDOUT = 30
N_FOLDS = 5


def make_splits() -> pd.DataFrame:
    df = load_train()
    rng = np.random.RandomState(SEED)
    holdout = set(rng.choice(df["prompt_id"].unique(), N_HOLDOUT, replace=False))
    dev = df[~df["prompt_id"].isin(holdout)].reset_index(drop=True)

    fold_of = {}
    for k, (_, va) in enumerate(GroupKFold(n_splits=N_FOLDS).split(dev, groups=dev["prompt_id"])):
        for p in dev.loc[va, "prompt_id"].unique():
            fold_of[p] = str(k)

    rows = [(p, "holdout") for p in sorted(holdout)] + sorted(fold_of.items())
    return pd.DataFrame(rows, columns=["prompt_id", "split"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if SPLITS_PATH.exists() and not args.force:
        raise SystemExit(f"{SPLITS_PATH} already exists; use --force to overwrite.")
    splits = make_splits()
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(SPLITS_PATH, index=False)
    print(splits["split"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
