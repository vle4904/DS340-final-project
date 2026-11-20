# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Checks that the evaluation setup can't leak. Run: python -m pytest -q"""
import pandas as pd

from src.data import load_dev, load_holdout, load_splits, load_train


def test_every_prompt_has_exactly_one_split():
    splits = load_splits()
    assert splits["prompt_id"].is_unique
    assert set(splits["prompt_id"]) == set(load_train()["prompt_id"])


def test_holdout_size_and_isolation():
    dev, hold = load_dev(), load_holdout()
    assert hold["prompt_id"].nunique() == 30
    assert not set(dev["prompt_id"]) & set(hold["prompt_id"])
    assert len(dev) + len(hold) == len(load_train())


def test_folds_are_grouped_by_prompt():
    dev = load_dev()
    assert sorted(dev["fold"].unique()) == [0, 1, 2, 3, 4]
    folds_per_prompt = dev.groupby("prompt_id")["fold"].nunique()
    assert (folds_per_prompt == 1).all(), "a prompt appears in more than one fold"


def test_every_fold_contains_every_model():
    dev = load_dev()
    per_fold = dev.groupby("fold")["model"].nunique()
    assert (per_fold == 18).all()
