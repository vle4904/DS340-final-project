# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Fit one config on the dev prompts and write a Kaggle submission.

    python -m src.predict configs/experiments/four_view_svc.yaml

Writes results/submissions/<name>.parquet with columns id, model
(the format of data/sample_submission.parquet). The holdout prompts are
NOT used for fitting; add --include-holdout only for the final submission
after the holdout has been evaluated once (done Dec 4; used for the Kaggle submission,
notebooks/04_kaggle_submission.ipynb).
"""
import argparse

import numpy as np
import pandas as pd

from .config import load_config
from .data import RESULTS_DIR, classes, load_dev, load_holdout, load_test
from .external import fit_pipeline, load_external, training_set
from .models import build_pipeline, predict_proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--include-holdout", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    train = load_dev()
    if args.include_holdout:
        train = pd.concat([train, load_holdout()], ignore_index=True)
    test = load_test()
    class_order = classes(train)

    ext_cfg = cfg.get("external")
    ext = load_external(ext_cfg["sources"]) if ext_cfg else None
    # Test prompts are unknown, so no topic filter here (eval_texts=None).
    X, Y, w, info = training_set(train["text"].to_numpy(), train["model"].to_numpy(), ext, ext_cfg)
    pipe = fit_pipeline(build_pipeline(cfg), X, Y, w)
    P = predict_proba(pipe, test["text"].to_numpy(), class_order)
    sub = pd.DataFrame({"id": test["id"].astype(str), "model": class_order[P.argmax(1)]})

    out = RESULTS_DIR / "submissions" / f"{cfg['name']}{'_full' if args.include_holdout else ''}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_parquet(out, index=False)
    np.save(out.with_suffix(".probs.npy"), P)
    print(f"Wrote {out} ({len(sub)} rows, fit on {len(train)} official + {info['external_kept']} external passages)")
    print(sub["model"].value_counts().to_string())


if __name__ == "__main__":
    main()
