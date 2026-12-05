# AI-assisted: drafted with Claude (Anthropic); reviewed by <teammate>.
"""Log out-of-fold predictions from a model trained elsewhere (Kaggle/Colab).

    python -m src.log_oof configs/experiments/deberta_small_ext_pool.yaml path/to/oof.npz --note "..."

The .npz must hold `ids`, `classes`, `probs` (one row per official dev passage,
columns in `classes` order), `folds` and `fingerprint` (written by notebook 03).
It is checked against our splits: exactly the dev ids, the right fold for every
id, the 18 classes in our order; and the fingerprint must match the config's
hyperparameters and external-data settings.
Then it is scored with the same metric code as src/run_cv.py, saved to
results/oof/<name>.npz and appended to results/experiments.csv.
"""
import argparse
import json
from datetime import datetime

import numpy as np

from .config import load_config
from .data import RESULTS_DIR, ROOT, classes, load_dev
from .metrics import summarize
from .run_cv import append_log, git_commit


def align(npz) -> tuple:
    """Return (dev, probs) with probs reordered to load_dev() row order. Raises on any mismatch."""
    dev = load_dev()
    class_order = classes(dev)
    ids = np.asarray(npz["ids"]).astype(str)
    if not np.array_equal(np.asarray(npz["classes"]).astype(str), class_order):
        raise ValueError("classes in the .npz differ from our class order")
    if len(ids) != len(set(ids)) or set(ids) != set(dev["id"].astype(str)):
        raise ValueError("ids in the .npz must be exactly the official dev ids, once each")
    pos = {i: n for n, i in enumerate(ids)}
    order = np.array([pos[i] for i in dev["id"].astype(str)])
    probs = np.asarray(npz["probs"], dtype=np.float64)[order]
    if probs.shape != (len(dev), len(class_order)) or not np.isfinite(probs).all():
        raise ValueError(f"probs must be a finite ({len(dev)}, {len(class_order)}) array")
    if "folds" not in npz:
        raise ValueError("the .npz has no `folds`; cannot check it against configs/splits.csv")
    if not np.array_equal(np.asarray(npz["folds"]).astype(int)[order], dev["fold"].to_numpy()):
        raise ValueError("folds in the .npz differ from configs/splits.csv")
    return dev, probs


def check_fingerprint(npz, cfg: dict) -> None:
    """The run's recorded settings must be the config's (catches a stale export or edited CFG)."""
    if "fingerprint" not in npz:
        raise ValueError("the .npz has no `fingerprint`; was it made by notebooks/03_deberta_kaggle.ipynb?")
    fp = json.loads(str(npz["fingerprint"]))
    expected = {k: v for k, v in cfg["model"].items() if k != "type"}
    problems = []
    if fp.get("name") != cfg["name"]:
        problems.append(f"name {fp.get('name')!r} != {cfg['name']!r}")
    if fp.get("cfg") != expected:
        problems.append(f"hyperparameters {fp.get('cfg')} != config {expected}")
    if fp.get("external") != cfg.get("external"):
        problems.append(f"external {fp.get('external')} != config {cfg.get('external')}")
    if problems:
        raise ValueError("fingerprint does not match the config: " + "; ".join(problems))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("npz")
    ap.add_argument("--note", default="")
    ap.add_argument("--seconds", type=int, default=0, help="training time reported by the notebook")
    args = ap.parse_args()

    cfg = load_config(args.config)
    npz = np.load(args.npz, allow_pickle=False)
    check_fingerprint(npz, cfg)
    dev, probs = align(npz)
    class_order = classes(dev)
    pred = class_order[probs.argmax(1)]
    s = summarize(dev["model"], pred, dev["fold"], class_order)

    out = RESULTS_DIR / "oof" / f"{cfg['name']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=dev["id"].to_numpy(dtype=str), probs=probs,
                        classes=class_order, folds=dev["fold"].to_numpy())
    append_log({
        "timestamp": datetime.now().isoformat(timespec="seconds"), "name": cfg["name"],
        "config": cfg["_path"], **{k: round(v, 4) for k, v in s.items() if k != "fold_ba"},
        "fold_ba": json.dumps(s["fold_ba"]), "seconds": args.seconds,
        "git_commit": git_commit(), "note": args.note,
    })
    print(f"BA {s['ba_mean']:.4f} ± {s['ba_std']:.4f} | lab acc {s['lab_acc']:.3f} | folds {s['fold_ba']}")
    print(f"Logged to {(RESULTS_DIR / 'experiments.csv').relative_to(ROOT)}; OOF saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
