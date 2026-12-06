# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Export each fold's exact training and validation sets for training elsewhere (Kaggle/Colab).

    python -m src.export_folds configs/experiments/deberta_small_ext_pool.yaml

Writes exports/<name>/:
- fold{k}_train.parquet  id, text, model, weight, is_external
                         = official rows of the other folds + external rows, after the same
                           topic filter and class weights as src/run_cv.py (src/external.py)
- fold{k}_valid.parquet  id, text, model: official rows of fold k (scored, never trained on)
- final_train.parquet    all dev rows + all external rows, no topic filter (fit for the test set)
- classes.json           the 18 labels in probability-column order
- manifest.json          config, row counts, filter settings

The holdout prompts are never exported (load_dev() drops them), so a model
trained from these files cannot see them. Upload the folder as a PRIVATE
Kaggle dataset; it contains competition data.
"""
import argparse
import json

import numpy as np
import pandas as pd

from .config import load_config
from .data import ROOT, classes, load_dev
from .external import TopicFilter, load_external, training_set

EXPORT_DIR = ROOT / "exports"


def _train_frame(texts, y, w, n_official, official_ids):
    n = len(texts)
    ids = list(official_ids) + [f"ext{i:06d}" for i in range(n - n_official)]
    return pd.DataFrame({"id": ids, "text": texts, "model": y,
                         "weight": np.ones(n) if w is None else w,
                         "is_external": np.arange(n) >= n_official})


def export(cfg: dict, out_dir=None) -> dict:
    out = (out_dir or EXPORT_DIR / cfg["name"])
    out.mkdir(parents=True, exist_ok=True)
    dev = load_dev()
    class_order = classes(dev)
    ext_cfg = cfg.get("external")
    ext = load_external(ext_cfg["sources"]) if ext_cfg else None
    topic = TopicFilter(ext["text"]) if ext is not None else None
    texts, y, folds = dev["text"].to_numpy(), dev["model"].to_numpy(), dev["fold"].to_numpy()

    manifest = {"config": cfg["_path"], "name": cfg["name"], "external": ext_cfg, "folds": {}}
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        assert not set(dev.prompt_id[tr]) & set(dev.prompt_id[va]), "prompt leaked across folds"
        X, Y, w, info = training_set(texts[tr], y[tr], ext, ext_cfg, eval_texts=texts[va], topic=topic)
        _train_frame(X, Y, w, int(tr.sum()), dev["id"][tr]).to_parquet(out / f"fold{k}_train.parquet", index=False)
        dev.loc[va, ["id", "text", "model"]].to_parquet(out / f"fold{k}_valid.parquet", index=False)
        manifest["folds"][int(k)] = {"train_official": int(tr.sum()), "valid": int(va.sum()), **info}

    X, Y, w, info = training_set(texts, y, ext, ext_cfg, eval_texts=None)
    _train_frame(X, Y, w, len(dev), dev["id"]).to_parquet(out / "final_train.parquet", index=False)
    manifest["final"] = {"train_official": len(dev), **info}
    (out / "classes.json").write_text(json.dumps(class_order.tolist()), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    m = export(cfg)
    print(json.dumps(m["folds"], indent=1))
    print(f"Wrote {EXPORT_DIR / cfg['name']}. Upload it as a PRIVATE Kaggle dataset.")


if __name__ == "__main__":
    main()
