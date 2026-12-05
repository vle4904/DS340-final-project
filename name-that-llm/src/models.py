# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Build a scikit-learn pipeline from a config, and get class probabilities from it."""
import numpy as np
from scipy.special import softmax
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .features import build_features


def build_classifier(spec: dict):
    kind = spec["type"]
    weight = spec.get("class_weight")  # None or "balanced"
    if kind == "majority":
        return DummyClassifier(strategy="most_frequent")
    if kind == "logreg":
        return LogisticRegression(C=spec.get("C", 10.0), max_iter=spec.get("max_iter", 3000),
                                  class_weight=weight)
    if kind == "svc":
        return LinearSVC(C=spec.get("C", 0.5), class_weight=weight, max_iter=spec.get("max_iter", 5000))
    if kind == "deberta":
        raise ValueError("DeBERTa configs are trained on Kaggle, not by run_cv: run "
                         "`python -m src.export_folds <config>`, train with notebooks/03_deberta_kaggle.ipynb, "
                         "then `python -m src.log_oof <config> <oof.npz>`")
    if kind == "blend":
        raise ValueError("Blend configs combine saved OOF files: run `python -m src.run_blend <config>`")
    raise ValueError(f"Unknown model type {kind!r}")


def build_pipeline(cfg: dict) -> Pipeline:
    clf = build_classifier(cfg["model"])
    if cfg["model"]["type"] == "majority":
        # The majority baseline ignores the text, but keep one cheap view so the API is uniform.
        return Pipeline([("features", build_features({"style": {}})), ("clf", clf)])
    return Pipeline([("features", build_features(cfg["features"])), ("clf", clf)])


def predict_proba(pipe: Pipeline, texts, class_order: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """(n, 18) probabilities with columns in `class_order`.

    LinearSVC has no predict_proba; we softmax its decision scores. Those are
    not calibrated probabilities, but they rank classes correctly and work
    for argmax, log-space blending and balancing.
    """
    clf = pipe[-1]
    if hasattr(clf, "predict_proba"):
        p = pipe.predict_proba(texts)
    else:
        p = softmax(pipe.decision_function(texts) / temperature, axis=1)
    cols = np.searchsorted(clf.classes_, class_order)
    if not np.array_equal(clf.classes_[cols], class_order):
        raise ValueError("Model classes do not match the expected class order")
    return p[:, cols]
