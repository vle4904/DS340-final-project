# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Joyce's Model 1.0 runs (trained in Colab), checked against our splits and scored with our metric.

    python -m src.joyce_results            # print the four runs
    python -m src.joyce_results --log      # also append them to results/experiments.csv (run once)

Her runs live in ds340_name_that_llm_model_training_joyce/ as per-passage predicted labels:
    Model 1.0/.../oof.csv                     official data only (features=style, method=LR)
    Model 1.0 with external data/.../augmented/fold_k.csv   + 24,443 nlm_matched_clean passages
Routes: flat = one 18-way classifier; soft = family-gate probability x within-family probability.

Nothing is trained here. Every run must cover exactly the official dev ids with the true labels and
folds of configs/splits.csv, or align() raises. Her holdout files are never read.
"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd

from .data import ROOT, classes, load_dev
from .metrics import summarize
from .run_cv import append_log, git_commit

JOYCE_DIR = ROOT / "ds340_name_that_llm_model_training_joyce"
OFFICIAL_DIR = JOYCE_DIR / "Model 1.0" / "DS340_Models_and_Results_joyce"
EXTERNAL_DIR = JOYCE_DIR / "Model 1.0 with external data" / "DS340_joyce_external_results"
NOTEBOOKS = {
    "official": "ds340_name_that_llm_model_training_joyce/Model 1.0/DS340_Model_Training_1.0_joyce.ipynb",
    "external": "ds340_name_that_llm_model_training_joyce/Model 1.0 with external data/"
                "DS340_Model_Training_1.0_joyce_external_data.ipynb",
}
RUNS = {  # our run name -> (which notebook, route)
    "joyce_lr_flat": ("official", "flat"),
    "joyce_lr_soft": ("official", "soft"),
    "joyce_ext_lr_flat": ("external", "flat"),
    "joyce_ext_lr_soft": ("external", "soft"),
}
NOTES = {
    "official": "Joyce, Colab: char 3-5 + word 1-2 + style, LR C=10",
    "external": "Joyce, Colab: same + 24,443 nlm_matched_clean rows (dedup vs train, no per-fold topic filter; "
                "CV may be slightly optimistic)",
}


def official_predictions() -> pd.DataFrame:
    """oof.csv rows of her best feature set and classifier: id, model, fold, flat, hard, soft, oracle."""
    oof = pd.read_csv(OFFICIAL_DIR / "oof.csv", dtype=str)
    oof = oof[(oof["features"] == "style") & (oof["method"] == "LR")]
    return oof.assign(fold=oof["fold"].astype(int))


def external_predictions() -> pd.DataFrame:
    """augmented/fold_1..5.csv stacked; her fold_k is validation fold k-1 (checked in align)."""
    parts = [pd.read_csv(EXTERNAL_DIR / "augmented" / f"fold_{k}.csv", dtype=str).assign(fold=k - 1)
             for k in range(1, 6)]
    return pd.concat(parts, ignore_index=True)


def align(pred: pd.DataFrame, dev: pd.DataFrame) -> pd.DataFrame:
    """Return pred in load_dev() order; raise unless ids, true labels and folds all match our splits."""
    if pred["id"].duplicated().any() or set(pred["id"]) != set(dev["id"]):
        raise ValueError("predictions must cover exactly the official dev ids, once each")
    pred = pred.set_index("id").loc[dev["id"]].reset_index()
    if not (pred["model"].to_numpy() == dev["model"].to_numpy()).all():
        raise ValueError("true labels differ from train.csv")
    if not (pred["fold"].to_numpy() == dev["fold"].to_numpy()).all():
        raise ValueError("folds differ from configs/splits.csv")
    return pred


def load_runs(dev: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """{run name: DataFrame aligned to load_dev() with columns id, model, fold, flat, soft (+ hard, oracle)}."""
    dev = load_dev() if dev is None else dev
    sources = {"official": align(official_predictions(), dev), "external": align(external_predictions(), dev)}
    return {name: sources[src] for name, (src, _) in RUNS.items()}


def score_runs(dev: pd.DataFrame | None = None) -> dict[str, dict]:
    dev = load_dev() if dev is None else dev
    runs, order = load_runs(dev), classes(dev)
    return {name: summarize(dev["model"], runs[name][route], dev["fold"], order)
            for name, (_, route) in RUNS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="store_true", help="append the four runs to results/experiments.csv")
    args = ap.parse_args()
    log_path = ROOT / "results" / "experiments.csv"
    if args.log and log_path.exists() and set(RUNS) & set(pd.read_csv(log_path)["name"]):
        raise SystemExit("Joyce's runs are already in results/experiments.csv; not logging them twice")
    for name, s in score_runs().items():
        print(f"{name:20s} BA {s['ba_mean']:.4f} ± {s['ba_std']:.4f} | lab acc {s['lab_acc']:.3f} | folds {s['fold_ba']}")
        if args.log:
            src, route = RUNS[name]
            append_log({
                "timestamp": datetime.now().isoformat(timespec="seconds"), "name": name,
                "config": NOTEBOOKS[src], **{k: round(v, 4) for k, v in s.items() if k != "fold_ba"},
                "fold_ba": json.dumps(s["fold_ba"]), "seconds": "", "git_commit": git_commit(),
                "note": f"{NOTES[src]}; route {route}",
            })
    if args.log:
        print("Logged to results/experiments.csv")


if __name__ == "__main__":
    main()
