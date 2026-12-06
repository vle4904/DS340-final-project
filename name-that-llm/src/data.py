# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Paths, label helpers and data loading.

Every script loads data through these functions so paths and the
dev/holdout split are defined in exactly one place.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CONFIG_DIR = ROOT / "configs"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
SPLITS_PATH = CONFIG_DIR / "splits.csv"

LABS = ("claude", "gemini", "glm", "gpt", "kimi", "qwen")


def lab_of(model_name: str) -> str:
    """Map a model label (e.g. 'gpt-5.6-luna') to its lab ('gpt')."""
    for lab in LABS:
        if model_name.startswith(lab):
            return lab
    raise ValueError(f"Unknown lab for model {model_name!r}")


def load_train() -> pd.DataFrame:
    """Official training data with an added `lab` column."""
    df = pd.read_csv(DATA_DIR / "train.csv")
    df["lab"] = df["model"].map(lab_of)
    return df


def load_test() -> pd.DataFrame:
    """Test rows with `id` and `text` kept exactly as strings.

    The hidden Kaggle test set may hold passages pandas would read as missing ("NA", "null",
    an empty field) or all-digit ids; both must survive as text, or TF-IDF fails on NaN.
    """
    df = pd.read_csv(DATA_DIR / "test.csv", dtype=str, keep_default_na=False)
    df["text"] = df["text"].fillna("")
    return df


def classes(df: pd.DataFrame | None = None) -> np.ndarray:
    """Sorted array of the 18 model labels. Column order of every probability matrix."""
    if df is None:
        df = load_train()
    return np.array(sorted(df["model"].unique()))


def load_splits() -> pd.DataFrame:
    """prompt_id -> split, where split is 'holdout' or a fold number '0'..'4'."""
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(f"{SPLITS_PATH} missing. Run: python -m src.make_splits")
    return pd.read_csv(SPLITS_PATH, dtype=str)


def load_dev() -> pd.DataFrame:
    """Training rows on non-holdout prompts, with an integer `fold` column.

    Holdout prompts are removed here, so code that uses load_dev() cannot
    accidentally train or tune on them.
    """
    df = load_train()
    splits = load_splits()
    df = df.merge(splits, on="prompt_id", how="left", validate="many_to_one")
    if df["split"].isna().any():
        raise ValueError("Some prompts are missing from configs/splits.csv")
    dev = df[df["split"] != "holdout"].copy()
    dev["fold"] = dev["split"].astype(int)
    return dev.drop(columns="split").reset_index(drop=True)


def load_holdout() -> pd.DataFrame:
    """Holdout rows. Only src/holdout.py should call this."""
    df = load_train().merge(load_splits(), on="prompt_id", how="left")
    return df[df["split"] == "holdout"].drop(columns="split").reset_index(drop=True)
