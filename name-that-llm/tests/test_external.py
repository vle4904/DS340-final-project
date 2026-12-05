# AI-assisted: drafted with Claude (Anthropic); reviewed by <teammate>.
"""External data must only ever join training, and keep classes balanced."""
import numpy as np
import pandas as pd
import pytest

import src.run_cv as run_cv_mod
from src.data import classes, load_dev
from src.external import TopicFilter, check_labels, cross_prompt_threshold, external_weights, similar_mask, training_set


def test_identical_topic_is_dropped_and_unrelated_kept():
    ref = ["Photosynthesis converts sunlight, water and carbon dioxide into glucose inside chloroplasts."]
    ext = ["Photosynthesis converts sunlight, water and carbon dioxide into glucose inside chloroplasts.",
           "The Roman senate debated grain prices while legions marched toward the northern frontier."]
    assert similar_mask(ext, ref, 0.5).tolist() == [True, False]


def test_paraphrase_on_same_topic_is_dropped():
    """Same prompt, different wording (the realistic case), at a dev-like threshold."""
    ref = ["The Carrington event of 1859 was a powerful geomagnetic storm: a solar flare and coronal "
           "mass ejection struck Earth, auroras glowed near the tropics and telegraph lines sparked."]
    ext = ["In September 1859 a coronal mass ejection hit the planet; telegraph operators saw sparks and "
           "auroras appeared far south. Astronomers later named this geomagnetic storm the Carrington event.",
           "Medieval guilds controlled who could practise a craft in a town and set prices for bread."]
    assert similar_mask(ext, ref, 0.27).tolist() == [True, False]


def test_flagged_passage_drops_its_whole_prompt_group():
    ref = ["Hawking radiation lets black holes slowly evaporate through quantum effects near the horizon."]
    ext = ["Hawking radiation means black holes evaporate through quantum effects at the event horizon.",
           "Imagine a cosmic object so dense that nothing escapes, slowly losing mass over eons.",
           "Bread rises because yeast ferments sugars and releases carbon dioxide gas.",
           "Hawking radiation causes black holes to lose mass through quantum effects near the horizon."]
    groups = ["pool:g1", "pool:g1", "pool:g2", ""]
    assert similar_mask(ext, ref, 0.27, groups).tolist() == [True, True, False, True]


def test_cross_prompt_threshold_ignores_same_prompt_pairs():
    topic = TopicFilter(["stars burn hydrogen", "rivers carve canyons", "bees make honey"])
    texts = ["stars burn hydrogen in their cores", "stars burn hydrogen and helium",
             "bees make honey from nectar"]
    t = cross_prompt_threshold(topic, texts, ["p1", "p1", "p2"], q=1.0)
    assert t < 0.5  # the near-identical pair shares a prompt, so it is excluded


def test_class_totals_are_balanced():
    y_off = np.array(["a"] * 10 + ["b"] * 20)
    y_ext = np.array(["a"] * 100 + ["b"] * 5)
    w = external_weights(y_off, y_ext, ratio=1.0)
    s = pd.Series(w).groupby(y_ext).sum()
    assert s["a"] == pytest.approx(10) and s["b"] == pytest.approx(20)
    w_half = external_weights(y_off, y_ext, ratio=0.5)
    assert pd.Series(w_half).groupby(y_ext).sum()["a"] == pytest.approx(5)


def test_unknown_labels_raise():
    with pytest.raises(ValueError):
        check_labels(["gpt-5.5", "not-a-model"], classes())


def test_training_set_without_external_is_unchanged():
    X, Y, w, info = training_set(["x", "y"], ["a", "b"], None, None)
    assert list(X) == ["x", "y"] and w is None and info["external_kept"] == 0


def test_cv_scores_only_official_rows(monkeypatch):
    """With external data on, OOF rows are exactly the official dev rows."""
    dev = load_dev()
    fake = pd.DataFrame({"text": [t + " extra words" for t in dev["text"].head(40)] +
                         ["A wholly unrelated paragraph about medieval shipbuilding and oak."] * 1,
                         "model": list(dev["model"].head(40)) + [dev["model"].iloc[0]],
                         "source": "fake", "group": ""})
    monkeypatch.setattr(run_cv_mod, "load_external", lambda sources: fake)
    cfg = {"name": "t", "features": {"style": {}}, "model": {"type": "logreg", "C": 1.0},
           "external": {"sources": ["fake"], "ratio": 1.0, "sim_threshold": 0.5}}
    out_dev, oof, pred, _ = run_cv_mod.run_cv(cfg, verbose=False)
    assert list(out_dev["id"]) == list(dev["id"])
    assert oof.shape == (len(dev), 18)
