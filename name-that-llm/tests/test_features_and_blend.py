# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
import numpy as np

from src.blend import balance, log_blend
from src.features import StyleFeatures, build_features, function_text, shape_text


def test_shape_view_removes_letters_keeps_punctuation():
    assert shape_text("Quantum mechanics, 1922 — done.") == "X x, 1922 — x."


def test_function_view_keeps_function_words_only():
    assert function_text("The beam split into two!") == "the CONTENT CONTENT into CONTENT !"


def test_style_features_shape_and_em_dash():
    X = StyleFeatures().transform(["A test — with a dash.", "No dash here."])
    assert X.shape == (2, len(StyleFeatures().get_feature_names_out()))
    names = list(StyleFeatures().get_feature_names_out())
    em = names.index("em_dash")
    assert X[0, em] > 0 and X[1, em] == 0


def test_feature_union_fits_on_small_corpus():
    texts = ["The cat sat — quietly.", "A dog ran; fast!", "The cat ran — fast.", "A dog sat; quietly!"]
    F = build_features({"char": {"ngram": [2, 3], "min_df": 1}, "style": {}})
    X = F.fit_transform(texts)
    assert X.shape[0] == 4


def test_log_blend_rows_sum_to_one():
    rng = np.random.default_rng(0)
    A, B = rng.dirichlet(np.ones(18), 50), rng.dirichlet(np.ones(18), 50)
    P = log_blend([A, B], [1.0, 0.5])
    assert np.allclose(P.sum(1), 1)


def test_balance_alpha_zero_is_identity_and_one_equalizes():
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(18) * 0.3, 360)
    assert np.allclose(balance(P, alpha=0.0), P)
    B = balance(P, alpha=1.0, iters=500)
    assert np.allclose(B.sum(1), 1)
    assert np.allclose(B.sum(0), 20, rtol=1e-3)
