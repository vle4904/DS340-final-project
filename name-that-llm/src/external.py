# AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le.
"""External training passages (public Kaggle datasets, see docs/data.md).

Rules (docs/data.md, "Rules for using it"):
- External rows only ever join the TRAINING part of a fit. Validation, holdout
  and every reported score use official rows only.
- Before each fit, external prompts that are too similar in topic to the passages
  being evaluated (the validation fold, or the holdout) are dropped, whole prompt
  groups at a time. The filter looks at text only, never at labels. Its
  vectorizer is fit on the external texts only.
- The similarity threshold is not tuned on accuracy. cross_prompt_threshold()
  derives it from dev text: the 99th percentile of each dev passage's highest
  similarity to a passage on a DIFFERENT prompt. Anything above it looks like
  the same prompt.
- Class weights keep the 18 classes balanced: external rows of class c get weight
  ratio * n_official_c / n_external_c, so each class's external total is
  `ratio` times its official total.

Config block, e.g.:
    external: {sources: [nlm_pool], ratio: 1.0, sim_threshold: 0.5}
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import DATA_DIR, classes

# name -> (path under data/, label column, prompt-group column or None)
SOURCES = {
    "nlm_pool": ("nlm-matched-clean/nlm_pool_v2.parquet", "model", "prompt_key"),
}


def load_external(sources) -> pd.DataFrame:
    """Columns text, model, source, group. Texts stripped, exact duplicates dropped.

    `group` identifies the external prompt ("" when the source has none)."""
    known = set(classes())
    frames = []
    for name in sources:
        if name not in SOURCES:
            raise ValueError(f"Unknown external source {name!r}; known: {sorted(SOURCES)}")
        rel, label_col, group_col = SOURCES[name]
        path = DATA_DIR / rel
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        group = df[group_col].fillna("").astype(str) if group_col else pd.Series("", index=df.index)
        df = pd.DataFrame({"text": df["text"].astype(str).str.strip(),
                           "model": df[label_col].astype(str), "source": name,
                           "group": [f"{name}:{g}" if g else "" for g in group]})
        frames.append(df)
    ext = pd.concat(frames, ignore_index=True)
    ext = ext[ext["text"].str.len() > 0].drop_duplicates("text").reset_index(drop=True)
    check_labels(ext["model"], known)
    return ext


def check_labels(labels, known) -> None:
    unknown = set(labels) - set(known)
    if unknown:
        raise ValueError(f"External data has labels that are not competition classes: {sorted(unknown)}")


class TopicFilter:
    """Topic similarity between external passages and reference passages.

    TF-IDF over content words (English stop words removed), cosine similarity.
    The vectorizer is fit on the external texts only, once; reference texts
    (validation or holdout passages) are only transformed. No labels are used.
    """

    def __init__(self, ext_texts):
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32)
        self.E = self.vec.fit_transform(list(ext_texts))

    def best_similarity(self, ref_texts, chunk: int = 4000) -> np.ndarray:
        """For each external passage, its highest cosine to any reference passage."""
        R = self.vec.transform(list(ref_texts)).T.tocsc()
        best = np.zeros(self.E.shape[0], dtype=np.float32)
        for s in range(0, self.E.shape[0], chunk):
            best[s:s + chunk] = (self.E[s:s + chunk] @ R).max(axis=1).toarray().ravel()
        return best

    def drop_mask(self, ref_texts, threshold: float, groups=None) -> np.ndarray:
        """True for external rows to drop. With `groups`, a flagged row drops its
        whole prompt group (rows with an empty group are judged one by one)."""
        flagged = self.best_similarity(ref_texts) > threshold
        if groups is None:
            return flagged
        groups = pd.Series(np.asarray(groups, dtype=object))
        bad = set(groups[flagged & (groups != "")])
        return flagged | groups.isin(bad).to_numpy()


def similar_mask(ext_texts, ref_texts, threshold: float, groups=None) -> np.ndarray:
    """One-off version of TopicFilter(ext_texts).drop_mask(...)."""
    return TopicFilter(ext_texts).drop_mask(ref_texts, threshold, groups)


def cross_prompt_threshold(topic: TopicFilter, texts, prompt_ids, q: float = 0.99) -> float:
    """Label-free threshold from dev text: the q-quantile, over dev passages, of
    each passage's highest similarity to a passage on a different prompt."""
    X = topic.vec.transform(list(texts))
    S = (X @ X.T).toarray()
    pid = np.asarray(prompt_ids)
    S[pid[:, None] == pid[None, :]] = -1.0     # ignore same-prompt pairs (and self)
    return float(np.quantile(S.max(axis=1), q))


def external_weights(y_official, y_external, ratio: float) -> np.ndarray:
    """Per-row weights for external rows (official rows keep weight 1)."""
    n_off = pd.Series(y_official).value_counts()
    n_ext = pd.Series(y_external).value_counts()
    per_class = ratio * n_off.reindex(n_ext.index).fillna(0) / n_ext
    return pd.Series(y_external).map(per_class).to_numpy(dtype=np.float64)


def training_set(texts, y, ext: pd.DataFrame | None, ext_cfg: dict | None, eval_texts=None,
                 topic: TopicFilter | None = None):
    """Official training rows + filtered external rows.

    Returns (texts, labels, sample_weight or None, info dict).
    eval_texts: the passages this fit will be scored on (validation fold or
    holdout); external passages similar to them are dropped. None = no filter
    (final fit for the hidden test set).
    topic: a TopicFilter already fit on ext["text"] (saves refitting per fold).
    """
    texts, y = np.asarray(texts, dtype=object), np.asarray(y, dtype=object)
    if ext is None or not ext_cfg:
        return texts, y, None, {"external_kept": 0, "external_dropped": 0}
    keep = np.ones(len(ext), dtype=bool)
    threshold = ext_cfg.get("sim_threshold")
    if eval_texts is not None and threshold is not None:
        topic = topic or TopicFilter(ext["text"])
        keep = ~topic.drop_mask(eval_texts, float(threshold), ext["group"].to_numpy())
    kept = ext[keep]
    w_ext = external_weights(y, kept["model"].to_numpy(), float(ext_cfg.get("ratio", 1.0)))
    all_texts = np.concatenate([texts, kept["text"].to_numpy(dtype=object)])
    all_y = np.concatenate([y, kept["model"].to_numpy(dtype=object)])
    weights = np.concatenate([np.ones(len(texts)), w_ext])
    return all_texts, all_y, weights, {"external_kept": int(keep.sum()),
                                       "external_dropped": int((~keep).sum())}


def fit_pipeline(pipe, texts, y, weights):
    """Fit a Pipeline whose last step is named 'clf', with optional sample weights."""
    if weights is None:
        return pipe.fit(texts, y)
    return pipe.fit(texts, y, clf__sample_weight=weights)
