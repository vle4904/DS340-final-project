# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Combine probability matrices and post-process them.

Not used by the baselines yet; ready for when we have several models.

- log_blend: weighted geometric mean (sum of weight * log p), the method
  used by the strongest public notebooks.
- balance:   Sinkhorn balancing toward equal predicted class totals, with a
  strength alpha in [0, 1]. alpha=0 changes nothing; alpha=1 is full Sinkhorn.
  The test set's per-model counts are NOT equal, so prefer partial alpha and
  remember that our balanced CV folds will always favour alpha=1.
"""
import numpy as np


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
