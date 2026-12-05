# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Combine probability matrices and post-process them.

- log_blend: weighted geometric mean (sum of weight * log p), the method
  used by the strongest public notebooks.
- balance:   Sinkhorn balancing toward equal predicted class totals, with a
  strength alpha in [0, 1]. alpha=0 changes nothing; alpha=1 is full Sinkhorn.
  The test set's per-model counts are NOT equal, so prefer partial alpha and
  remember that our balanced CV folds will always favour alpha=1.
- nested_weights: pick blend weights for each fold on the OTHER folds'
  out-of-fold predictions only, so a fold's labels never choose its own weight.
"""
import itertools

import numpy as np
from sklearn.metrics import balanced_accuracy_score


def log_blend(probs: list, weights: list) -> np.ndarray:
    if len(probs) != len(weights) or not probs:
        raise ValueError("Need one weight per probability matrix")
    logit = sum(w * np.log(np.clip(p, 1e-9, 1.0)) for p, w in zip(probs, weights))
    logit -= logit.max(1, keepdims=True)
    out = np.exp(logit)
    return out / out.sum(1, keepdims=True)


def balance(P: np.ndarray, alpha: float = 1.0, iters: int = 300, target=None) -> np.ndarray:
    """Scale each class column by c**alpha, where c is the full Sinkhorn scaling."""
    P = np.asarray(P, dtype=np.float64)
    n, k = P.shape
    target = np.full(k, n / k) if target is None else np.asarray(target, dtype=np.float64)
    c = np.ones(k)
    for _ in range(iters):
        R = P * c
        R /= R.sum(1, keepdims=True)
        c *= target / R.sum(0)
    R = P * c ** alpha
    return R / R.sum(1, keepdims=True)


def weight_grid(n_members: int, step: float = 0.05) -> list:
    """All weight vectors on a simplex grid (non-negative, summing to 1), first member first.
    The order sets the tie-break: earlier entries give more weight to the first member."""
    k = int(round(1 / step))
    out = [np.array(c) / k for c in itertools.product(range(k, -1, -1), repeat=n_members) if sum(c) == k]
    return out


def nested_weights(probs: list, y, folds, class_order, grid=None):
    """Blend out-of-fold probabilities with weights chosen inside each fold.

    For each fold k, every weight vector in `grid` is scored by balanced accuracy
    (mean over the other folds, each scored separately) on the rows NOT in fold k;
    the best one blends fold k. Ties go to the earliest grid entry (most weight on
    probs[0], our strongest single model). Returns (blended probs, {fold: weights}).
    """
    y, folds, class_order = np.asarray(y), np.asarray(folds), np.asarray(class_order)
    grid = weight_grid(len(probs)) if grid is None else [np.asarray(w, dtype=float) for w in grid]
    preds = [class_order[log_blend(probs, w).argmax(1)] for w in grid]
    fold_ids = np.unique(folds)
    # score[g, j] = BA of grid entry g on fold j (each fold scored on its own rows only)
    score = np.array([[balanced_accuracy_score(y[folds == j], p[folds == j]) for j in fold_ids] for p in preds])
    out = np.zeros_like(np.asarray(probs[0], dtype=np.float64))
    chosen = {}
    for col, k in enumerate(fold_ids):
        inner = score[:, fold_ids != k].mean(1)          # uses only the other folds' labels
        best = int(np.flatnonzero(inner == inner.max())[0])
        chosen[int(k)] = [round(float(v), 4) for v in grid[best]]
        rows = folds == k
        out[rows] = log_blend([np.asarray(p)[rows] for p in probs], grid[best])
    return out, chosen
