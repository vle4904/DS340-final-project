# AI-assisted: drafted with Claude (Anthropic); reviewed by <teammate>.
"""Blend weights must be chosen without the labels of the fold they are applied to."""
import numpy as np
import pytest

from src.blend import log_blend, nested_weights, weight_grid
from src.data import classes, load_dev
from src.run_blend import load_members


def _toy(seed=0, n_per_fold=60, k=4):
    rng = np.random.default_rng(seed)
    C = np.array([f"c{i}" for i in range(k)])
    folds = np.repeat(np.arange(5), n_per_fold)
    y = C[rng.integers(0, k, len(folds))]
    onehot = (y[:, None] == C).astype(float)
    a = rng.dirichlet(np.ones(k), len(y)) + 0.6 * onehot      # informative model
    b = rng.dirichlet(np.ones(k), len(y)) + 0.3 * onehot      # weaker model
    return [a / a.sum(1, keepdims=True), b / b.sum(1, keepdims=True)], y, folds, C


def test_weight_grid_sums_to_one_and_starts_with_first_member():
    g = weight_grid(2, 0.25)
    assert all(np.isclose(w.sum(), 1) and (w >= 0).all() for w in g)
    assert np.allclose(g[0], [1, 0]) and len(g) == 5
    assert len(weight_grid(3, 0.5)) == 6


def test_fold_labels_do_not_choose_their_own_weight():
    probs, y, folds, C = _toy()
    _, chosen = nested_weights(probs, y, folds, C)
    rng = np.random.default_rng(1)
    for k in range(5):
        y2 = y.copy()
        y2[folds == k] = rng.permutation(C.repeat(100))[: (folds == k).sum()]   # scramble fold k's labels
        out2, chosen2 = nested_weights(probs, y2, folds, C)
        assert chosen2[k] == chosen[k]
        assert np.allclose(out2[folds == k], log_blend([p[folds == k] for p in probs], chosen[k]))


def test_blend_rows_use_their_fold_weight():
    probs, y, folds, C = _toy(seed=3)
    out, chosen = nested_weights(probs, y, folds, C, grid=[[1, 0], [0.5, 0.5]])
    for k, w in chosen.items():
        assert np.allclose(out[folds == k], log_blend([p[folds == k] for p in probs], w))


def test_load_members_rejects_mismatched_ids(tmp_path):
    dev = load_dev()
    ids, f = dev["id"].to_numpy(dtype=str), dev["fold"].to_numpy()
    p = np.full((len(dev), 18), 1 / 18)
    np.savez(tmp_path / "good.npz", ids=ids, probs=p, classes=classes(dev), folds=f)
    np.savez(tmp_path / "bad.npz", ids=ids[1:], probs=p[1:], classes=classes(dev), folds=f[1:])
    np.savez(tmp_path / "good2.npz", ids=ids, probs=p, classes=classes(dev), folds=f)
    dev2, probs = load_members(["good", "good2"], tmp_path)          # matching members load
    assert len(probs) == 2 and probs[0].shape == (len(dev2), 18)
    with pytest.raises(ValueError):
        load_members(["good", "bad"], tmp_path)
    with pytest.raises(ValueError):
        load_members(["good", "good"], tmp_path)        # the same member twice
