"""Lightweight TF-IDF embedder for memory content."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfEmbedder:
    """Encodes text into TF-IDF vectors for similarity computation.

    Fit on the full memory corpus first, then use encode() for individual texts.
    """

    def __init__(self, max_features: int = 5000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, corpus: list) -> "TfidfEmbedder":
        self.vectorizer.fit(corpus)
        self._fitted = True
        return self

    def encode(self, text: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before encode()")
        return self.vectorizer.transform([text]).toarray()[0]

    def batch_encode(self, texts: list) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before batch_encode()")
        return self.vectorizer.transform(texts).toarray()

    def similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        v1 = vec1.reshape(1, -1)
        v2 = vec2.reshape(1, -1)
        return float(cosine_similarity(v1, v2)[0][0])
