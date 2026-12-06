# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Blend saved out-of-fold predictions and log the result like any other experiment.

    python -m src.run_blend configs/experiments/blend_ngram_deberta_ext.yaml --note "..."

The config names its members (experiment names with a file in results/oof/):

    name: blend_ngram_deberta_ext
    model: {type: blend, members: [four_view_style_svc_ext_pool, deberta_small_ext_pool], step: 0.05}

Every member must cover exactly the official dev ids with the folds of
configs/splits.csv. Blend weights are chosen per fold on the other folds'
out-of-fold predictions (src/blend.py: nested_weights), so no fold's labels
choose its own weights. Nothing is retrained here, and the holdout is never read.
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np

from .blend import nested_weights, weight_grid
from .config import load_config
from .data import RESULTS_DIR, ROOT, classes, load_dev
from .log_oof import align
from .metrics import summarize
from .run_cv import append_log, git_commit

OOF_DIR = RESULTS_DIR / "oof"


def load_members(names, oof_dir=OOF_DIR):
    """(dev, [probs per member]) in load_dev() order; align() rejects wrong ids, classes or folds."""
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("a blend needs at least two different members")
    probs = []
    for name in names:
        path = oof_dir / f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run or log the experiment {name!r} first")
        dev, p = align(np.load(path, allow_pickle=False))
        probs.append(p)
    return dev, probs


def run_blend(cfg: dict, oof_dir=OOF_DIR):
    spec = cfg["model"]
    if spec.get("type") != "blend":
        raise ValueError("run_blend needs model.type: blend")
    dev, probs = load_members(spec["members"], oof_dir)
    class_order = classes(dev)
    grid = weight_grid(len(probs), spec.get("step", 0.05))
    blended, chosen = nested_weights(probs, dev["model"], dev["fold"], class_order, grid)
    pred = class_order[blended.argmax(1)]
    return dev, blended, chosen, summarize(dev["model"], pred, dev["fold"], class_order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    t0 = time.time()
    dev, blended, chosen, s = run_blend(cfg)
    members = cfg["model"]["members"]
    print("weights chosen per fold (members: " + ", ".join(members) + "):")
    for k, w in chosen.items():
        print(f"  fold {k}: {w}")
    print(f"BA {s['ba_mean']:.4f} ± {s['ba_std']:.4f} | lab acc {s['lab_acc']:.3f} | folds {s['fold_ba']}")
    if args.no_log:
        return
    out = OOF_DIR / f"{cfg['name']}.npz"
    np.savez_compressed(out, ids=dev["id"].to_numpy(dtype=str), probs=blended,
                        classes=classes(dev), folds=dev["fold"].to_numpy())
    note = (args.note + " | " if args.note else "") + "weights " + json.dumps(chosen)
    append_log({
        "timestamp": datetime.now().isoformat(timespec="seconds"), "name": cfg["name"],
        "config": cfg["_path"], **{k: round(v, 4) for k, v in s.items() if k != "fold_ba"},
        "fold_ba": json.dumps(s["fold_ba"]), "seconds": int(time.time() - t0),
        "git_commit": git_commit(), "note": note,
    })
    print(f"Logged to {(RESULTS_DIR / 'experiments.csv').relative_to(ROOT)}; OOF saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
