# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Joyce's Colab runs must use our splits and reproduce her reported scores with our metric."""
import numpy as np
import pandas as pd
import pytest

from src.data import load_dev
from src.joyce_results import EXTERNAL_DIR, JOYCE_DIR, OFFICIAL_DIR, align, load_runs, score_runs

pytestmark = pytest.mark.skipif(not JOYCE_DIR.exists(), reason="Joyce's folder not present")


def test_runs_cover_dev_with_our_folds():
    dev = load_dev()
    for name, run in load_runs(dev).items():
        assert (run["id"].to_numpy() == dev["id"].to_numpy()).all(), name
        assert (run["fold"].to_numpy() == dev["fold"].to_numpy()).all(), name


def test_scores_match_her_reported_fold_ba():
    s = score_runs()
    folds = pd.read_csv(OFFICIAL_DIR / "folds.csv")
    mine = folds[(folds.features == "style") & (folds.method == "LR")]
    for route in ("flat", "soft"):
        theirs = mine[mine.route == route].sort_values("fold").ba.to_numpy()
        assert np.allclose(s[f"joyce_lr_{route}"]["fold_ba"], theirs, atol=1e-4)
    ext = pd.read_csv(EXTERNAL_DIR / "metrics_by_split.csv")
    ext = ext[(ext.training == "augmented") & ext.split.str.startswith("fold_")]
    for route in ("flat", "soft"):
        theirs = ext[ext.route == route].sort_values("split").balanced_accuracy.to_numpy()
        assert np.allclose(s[f"joyce_ext_lr_{route}"]["fold_ba"], theirs, atol=1e-4)


def test_align_rejects_wrong_folds_and_missing_ids():
    dev = load_dev()
    good = dev[["id", "model", "fold"]].assign(flat=dev["model"])
    align(good, dev)
    with pytest.raises(ValueError):
        align(good.assign(fold=(good["fold"] + 1) % 5), dev)
    with pytest.raises(ValueError):
        align(good.iloc[1:], dev)
