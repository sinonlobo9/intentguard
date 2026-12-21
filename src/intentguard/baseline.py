"""Classical baseline: TF-IDF word + character n-grams with logistic regression.

A fine-tuned transformer has to beat this to justify its cost.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def make_baseline(seed: int = 42) -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        ]
    )
    return Pipeline([("tfidf", features), ("clf", LogisticRegression(C=10.0, max_iter=2000, random_state=seed))])


def baseline_logits(pipe: Pipeline, texts: list[str]) -> np.ndarray:
    """Log-probabilities, so the same metric code works for every model."""
    return np.log(pipe.predict_proba(texts) + 1e-12)
