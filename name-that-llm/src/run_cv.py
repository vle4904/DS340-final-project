# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Run prompt-grouped 5-fold CV for one config and log the result.

    python -m src.run_cv configs/experiments/four_view_svc.yaml --note "baseline"

Outputs
- one appended row in results/experiments.csv
- out-of-fold probabilities in results/oof/<name>.npz (for blending and error analysis)

Every vectorizer and model is fit inside the training part of each fold.
Holdout prompts are never loaded (load_dev() drops them).
If the config has an `external` block, external passages join the training
part only, after dropping those similar to the validation fold (src/external.py).
"""
import argparse
import csv
import json
import subprocess
import time
from datetime import datetime

import numpy as np

from .config import load_config
from .data import RESULTS_DIR, ROOT, classes, load_dev
from .external import TopicFilter, fit_pipeline, load_external, training_set
from .metrics import summarize
from .models import build_pipeline, predict_proba

LOG_PATH = RESULTS_DIR / "experiments.csv"
LOG_COLUMNS = ["timestamp", "name", "config", "ba_mean", "ba_std", "ba_pooled", "lab_acc",
               "within_lab_error_share", "fold_ba", "seconds", "git_commit", "note"]


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (out.stdout.strip() or "none") + ("-dirty" if dirty else "")
    except Exception:
        return "none"


def run_cv(cfg: dict, verbose: bool = True):
    dev = load_dev()
    class_order = classes(dev)
    texts, y, folds = dev["text"].to_numpy(), dev["model"].to_numpy(), dev["fold"].to_numpy()
    ext_cfg = cfg.get("external")
    ext = load_external(ext_cfg["sources"]) if ext_cfg else None
    topic = TopicFilter(ext["text"]) if ext is not None else None
    oof = np.zeros((len(dev), len(class_order)))
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        assert not set(dev.prompt_id[tr]) & set(dev.prompt_id[va]), "prompt leaked across folds"
        X, Y, w, info = training_set(texts[tr], y[tr], ext, ext_cfg, eval_texts=texts[va], topic=topic)
        pipe = fit_pipeline(build_pipeline(cfg), X, Y, w)
        oof[va] = predict_proba(pipe, texts[va], class_order)
        if verbose:
            extra = (f" (external kept {info['external_kept']}, dropped {info['external_dropped']})"
                     if ext_cfg else "")
            print(f"  fold {k}: done{extra}", flush=True)
    pred = class_order[oof.argmax(1)]
    return dev, oof, pred, summarize(y, pred, folds, class_order)


def append_log(row: dict):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-log", action="store_true", help="don't append to experiments.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    print(f"Running {cfg['name']} ({cfg['_path']})", flush=True)
    t0 = time.time()
    dev, oof, pred, s = run_cv(cfg)
    seconds = round(time.time() - t0)

    out = RESULTS_DIR / "oof" / f"{cfg['name']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=dev["id"].to_numpy(dtype=str), probs=oof,
                        classes=classes(dev), folds=dev["fold"].to_numpy())

    print(f"BA {s['ba_mean']:.4f} ± {s['ba_std']:.4f} (pooled {s['ba_pooled']:.4f}) | "
          f"lab acc {s['lab_acc']:.3f} | within-lab error share {s['within_lab_error_share']:.2f} | {seconds}s")
    if not args.no_log:
        append_log({
            "timestamp": datetime.now().isoformat(timespec="seconds"), "name": cfg["name"],
            "config": cfg["_path"], **{k: round(v, 4) for k, v in s.items() if k != "fold_ba"},
            "fold_ba": json.dumps(s["fold_ba"]), "seconds": seconds,
            "git_commit": git_commit(), "note": args.note,
        })
        print(f"Logged to {LOG_PATH.relative_to(ROOT)}; OOF saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
