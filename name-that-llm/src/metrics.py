# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Evaluation metrics. Balanced accuracy is the competition metric."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score

from .data import lab_of


def summarize(y_true, y_pred, folds, class_order) -> dict:
    """Headline numbers for one experiment."""
    y_true, y_pred, folds = map(np.asarray, (y_true, y_pred, folds))
    per_fold = [balanced_accuracy_score(y_true[folds == k], y_pred[folds == k]) for k in np.unique(folds)]
    true_lab = np.array([lab_of(m) for m in y_true])
    pred_lab = np.array([lab_of(m) for m in y_pred])
    wrong = y_true != y_pred
    return {
        "ba_mean": float(np.mean(per_fold)),
        "ba_std": float(np.std(per_fold)),
        "ba_pooled": float(balanced_accuracy_score(y_true, y_pred)),
        "lab_acc": float((true_lab == pred_lab).mean()),
        "within_lab_error_share": float((true_lab[wrong] == pred_lab[wrong]).mean()) if wrong.any() else 0.0,
        "fold_ba": [round(float(s), 4) for s in per_fold],
    }


def per_class_recall(y_true, y_pred, class_order) -> pd.Series:
    r = recall_score(y_true, y_pred, labels=class_order, average=None, zero_division=0)
    return pd.Series(r, index=class_order).sort_values()


def confusion(y_true, y_pred, class_order, normalize="true") -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=class_order, normalize=normalize)
    return pd.DataFrame(cm, index=class_order, columns=class_order)


def top_confusions(y_true, y_pred, class_order, k=10) -> pd.DataFrame:
    cm = confusion(y_true, y_pred, class_order, normalize=None)
    pairs = [(t, p, int(cm.loc[t, p])) for t in class_order for p in class_order if t != p and cm.loc[t, p] > 0]
    pairs.sort(key=lambda x: -x[2])
    return pd.DataFrame(pairs[:k], columns=["true", "predicted", "count"])
