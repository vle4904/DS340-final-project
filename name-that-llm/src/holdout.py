# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Evaluate configs ONCE on the 30 held-out prompts (planned for Dec 1).

    python -m src.holdout configs/experiments/a.yaml configs/experiments/b.yaml --confirm

Fits each config on all dev prompts, scores the holdout prompts and appends
to results/holdout_log.csv. The --confirm flag exists so this can't run by
accident. Do not change any model after looking at these numbers: that turns
the holdout into another validation set.
"""
import argparse
import csv
from datetime import datetime

from .config import load_config
from .data import RESULTS_DIR, classes, load_dev, load_holdout
from .external import fit_pipeline, load_external, training_set
from .metrics import summarize
from .models import build_pipeline, predict_proba

LOG = RESULTS_DIR / "holdout_log.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--confirm", action="store_true")
    args = ap.parse_args()
    if not args.confirm:
        raise SystemExit("Refusing to touch the holdout without --confirm. See the docstring.")

    dev, hold = load_dev(), load_holdout()
    class_order = classes(dev)
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "name", "config", "ba", "lab_acc"])
        for path in args.configs:
            cfg = load_config(path)
            ext_cfg = cfg.get("external")
            ext = load_external(ext_cfg["sources"]) if ext_cfg else None
            # External passages similar to the holdout passages are dropped (text only, no labels).
            X, Y, wts, _ = training_set(dev["text"].to_numpy(), dev["model"].to_numpy(), ext, ext_cfg,
                                        eval_texts=hold["text"].to_numpy())
            pipe = fit_pipeline(build_pipeline(cfg), X, Y, wts)
            pred = class_order[predict_proba(pipe, hold["text"].to_numpy(), class_order).argmax(1)]
            s = summarize(hold["model"], pred, [0] * len(hold), class_order)
            w.writerow([datetime.now().isoformat(timespec="seconds"), cfg["name"], cfg["_path"],
                        round(s["ba_mean"], 4), round(s["lab_acc"], 4)])
            print(f"{cfg['name']}: holdout BA {s['ba_mean']:.4f} | lab acc {s['lab_acc']:.3f}")


if __name__ == "__main__":
    main()
