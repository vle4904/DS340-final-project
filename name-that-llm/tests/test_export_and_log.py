# AI-assisted: drafted with Claude (Anthropic); reviewed by <teammate>.
"""Fold exports for Kaggle must match our splits exactly; logged OOF files must be checked."""
import json

import numpy as np
import pandas as pd
import pytest

import src.export_folds as ef
from src.data import classes, load_dev, load_holdout
from src.config import load_config
from src.log_oof import align, check_fingerprint


def _check_export(out, dev):
    hold_ids = set(load_holdout()["id"])
    for k in range(5):
        tr = pd.read_parquet(out / f"fold{k}_train.parquet")
        va = pd.read_parquet(out / f"fold{k}_valid.parquet")
        assert set(va["id"]) == set(dev.loc[dev.fold == k, "id"])
        assert set(tr.loc[~tr.is_external, "id"]) == set(dev.loc[dev.fold != k, "id"])
        assert not set(tr["id"]) & set(va["id"])
        assert not (set(tr["text"]) & set(va["text"]))
        assert not (set(tr["id"]) | set(va["id"])) & hold_ids
    final = pd.read_parquet(out / "final_train.parquet")
    assert set(final.loc[~final.is_external, "id"]) == set(dev["id"])
    assert json.loads((out / "classes.json").read_text()) == classes(dev).tolist()


def test_export_official_only(tmp_path):
    dev = load_dev()
    cfg = {"name": "t", "_path": "t.yaml", "model": {"type": "deberta"}}
    ef.export(cfg, out_dir=tmp_path)
    _check_export(tmp_path, dev)
    tr = pd.read_parquet(tmp_path / "fold0_train.parquet")
    assert not tr["is_external"].any() and (tr["weight"] == 1).all()


def test_export_with_external_filters_validation_topics(tmp_path, monkeypatch):
    dev = load_dev()
    va0 = dev[dev.fold == 0]
    copy_of_valid = va0["text"].iloc[0] + " Indeed."            # same topic as a fold-0 validation passage
    unrelated = "Frabjous borogoves gyre and gimble in the wabe while mome raths outgrabe."  # no shared vocabulary
    fake = pd.DataFrame({"text": [copy_of_valid, unrelated], "model": [va0["model"].iloc[0], dev["model"].iloc[0]],
                         "source": "fake", "group": ["", ""]})
    monkeypatch.setattr(ef, "load_external", lambda sources: fake)
    cfg = {"name": "t", "_path": "t.yaml", "model": {"type": "deberta"},
           "external": {"sources": ["fake"], "ratio": 1.0, "sim_threshold": 0.1923}}
    ef.export(cfg, out_dir=tmp_path)
    _check_export(tmp_path, dev)
    tr0 = pd.read_parquet(tmp_path / "fold0_train.parquet")
    assert copy_of_valid not in set(tr0["text"]) and unrelated in set(tr0["text"])
    final = pd.read_parquet(tmp_path / "final_train.parquet")
    assert final["is_external"].sum() == 2          # no filter for the final fit


def _fake_npz(dev, rng):
    order = rng.permutation(len(dev))
    return {"ids": dev["id"].to_numpy(dtype=str)[order],
            "probs": rng.dirichlet(np.ones(18), len(dev)),
            "classes": classes(dev), "folds": dev["fold"].to_numpy()[order]}


def test_align_reorders_to_dev_order():
    dev, rng = load_dev(), np.random.default_rng(0)
    z = _fake_npz(dev, rng)
    _, probs = align(z)
    pos = {i: n for n, i in enumerate(z["ids"])}
    first = dev["id"].iloc[0]
    assert np.allclose(probs[0], z["probs"][pos[first]])


@pytest.mark.parametrize("breakage", ["missing_id", "wrong_classes", "wrong_fold", "no_folds"])
def test_align_rejects_mismatches(breakage):
    dev, rng = load_dev(), np.random.default_rng(1)
    z = _fake_npz(dev, rng)
    if breakage == "missing_id":
        z = {k: (v[1:] if k in ("ids", "probs", "folds") else v) for k, v in z.items()}
    elif breakage == "wrong_classes":
        z["classes"] = z["classes"][::-1]
    elif breakage == "wrong_fold":
        z["folds"] = (z["folds"] + 1) % 5
    else:
        del z["folds"]
    with pytest.raises(ValueError):
        align(z)


def _fingerprint(config, **override):
    fp = {"cfg": {k: v for k, v in config["model"].items() if k != "type"},
          "external": config.get("external"), "name": config["name"]}
    fp.update(override)
    return {"fingerprint": json.dumps(fp, sort_keys=True)}


def test_fingerprint_must_match_config():
    cfg = load_config("configs/experiments/deberta_small_ext_pool.yaml")
    hyper = {k: v for k, v in cfg["model"].items() if k != "type"}
    check_fingerprint(_fingerprint(cfg), cfg)                      # matches: no error
    bad_cases = [
        _fingerprint(cfg, external=dict(cfg["external"], sim_threshold=0.2686)),   # stale export
        _fingerprint(cfg, name="other"),
        _fingerprint(cfg, cfg=dict(hyper, epochs=5)),                              # edited CFG
        {},                                                                        # no fingerprint
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            check_fingerprint(bad, cfg)

