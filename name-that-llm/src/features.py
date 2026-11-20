# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""Text feature views.

Each view is a scikit-learn transformer. A config chooses which views to use
and how much weight each gets; build_features() combines them.

Views
- char:     raw character n-grams (typography, punctuation, sub-word habits)
- word:     word + punctuation n-grams (word choice)
- shape:    character n-grams of the text with letters collapsed to X/x
            ("Quantum mechanics, 1922" -> "X x, 1922"): rhythm, not topic
- function: word n-grams with every content word replaced by CONTENT
            ("the beam split into two" -> "the CONTENT CONTENT into CONTENT")
- style:    ~20 dense stylometric rates (em-dash, curly quotes, sentence length...)

The shape/function idea comes from public Kaggle notebooks (see docs/citations.md).
"""
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

WORD_TOKEN = r"(?u)\b\w+\b|[^\w\s]"  # keep punctuation as tokens

FUNCTION_WORDS = frozenset("""
a an the and or but if while although because as so than that which who whom whose
this these those it its they them their theirs he him his she her hers we us our ours
you your yours i me my mine in on at to from with without for of by over under between
through into about is are was were be been being have has had do does did can could
will would shall should may might must not no nor all any some each every both either
neither other another such only also just very too more most less least here there
when where why how what whether then now still yet even much many few little
""".split())


# Module-level functions (not lambdas) so fitted pipelines can be pickled.
def shape_text(text: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0][0].isupper() else "x", text)


def function_text(text: str) -> str:
    tokens = re.findall(r"\w+|[^\w\s]", text)
    return " ".join(t.lower() if (t.lower() in FUNCTION_WORDS or not t.isalnum()) else "CONTENT"
                    for t in tokens)


def _map(fn):
    def apply(texts):
        return [fn(t) for t in texts]
    apply.__name__ = f"map_{fn.__name__}"
    return apply


map_shape = _map(shape_text)
map_function = _map(function_text)


class StyleFeatures(BaseEstimator, TransformerMixin):
    """Dense stylometric rates. Counts are per 100 words so length doesn't dominate."""

    CHAR_PATTERNS = {
        "em_dash": "—", "en_dash": "–", "curly_apostrophe": "’", "curly_quote": "[“”]",
        "straight_apostrophe": "'", "straight_quote": '"', "semicolon": ";", "colon": ":",
        "paren": r"\(", "question": r"\?", "exclaim": "!", "ellipsis": r"…|\.\.\.",
        "comma": ",", "newline": "\n", "digit": r"\d", "hyphen_word": r"\w-\w",
    }

    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.CHAR_PATTERNS) + [
            "log_words", "mean_sentence_len", "std_sentence_len", "mean_word_len", "upper_ratio"])

    def transform(self, X):
        rows = []
        for text in X:
            words = text.split()
            n = max(len(words), 1)
            rates = [len(re.findall(p, text)) * 100 / n for p in self.CHAR_PATTERNS.values()]
            sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
            slen = [len(s.split()) for s in sents] or [n]
            letters = [c for c in text if c.isalpha()]
            rows.append(rates + [
                np.log(n), float(np.mean(slen)), float(np.std(slen)),
                float(np.mean([len(w) for w in words])) if words else 0.0,
                sum(c.isupper() for c in letters) / max(len(letters), 1),
            ])
        return np.asarray(rows, dtype=np.float64)


def _tfidf(analyzer, ngram, max_features, min_df=2, **kw):
    return TfidfVectorizer(analyzer=analyzer, ngram_range=tuple(ngram), max_features=max_features,
                           min_df=min_df, sublinear_tf=True, lowercase=False, dtype=np.float32, **kw)


def build_view(name: str, opts: dict):
    ngram = opts.get("ngram")
    max_features = opts.get("max_features")
    min_df = opts.get("min_df", 2)
    if name == "char":
        return _tfidf("char", ngram or (3, 5), max_features, min_df)
    if name == "word":
        return _tfidf("word", ngram or (1, 2), max_features, min_df, token_pattern=WORD_TOKEN)
    if name == "shape":
        return make_pipeline(FunctionTransformer(map_shape),
                             _tfidf("char", ngram or (2, 6), max_features, min_df))
    if name == "function":
        return make_pipeline(FunctionTransformer(map_function),
                             _tfidf("word", ngram or (1, 3), max_features, min_df, token_pattern=r"\S+"))
    if name == "style":
        return make_pipeline(StyleFeatures(), StandardScaler())
    raise ValueError(f"Unknown feature view {name!r}")


def build_features(views: dict) -> FeatureUnion:
    """views: {view_name: {ngram, max_features, weight}} from a config file."""
    if not views:
        raise ValueError("Config has no feature views")
    return FeatureUnion(
        [(name, build_view(name, opts or {})) for name, opts in views.items()],
        transformer_weights={name: float((opts or {}).get("weight", 1.0)) for name, opts in views.items()},
    )
