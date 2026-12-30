"""Query-embedding features for the router (Forge found query embeddings to be the single most useful router input).

QueryEmbedder compresses the retriever's own query encoder output to EMB_DIM unit-variance PCA components fitted on the TRAINING
questions only, so the linear / small-MLP controller does not drown in 768 dimensions with a few hundred training queries."""
from __future__ import annotations
import numpy as np

EMB_DIM = 8


class QueryEmbedder:
    def __init__(self, embed_fn, k: int = EMB_DIM):
        self.embed_fn, self.k = embed_fn, k
        self.mean = self.comp = self.scale = None
        self._cache = {}

    def fit(self, questions):
        return self.fit_vectors(self.embed_fn(list(questions)))

    def project(self, vec) -> np.ndarray:
        """Project an already-computed raw vector (e.g. an LLM hidden state) with the fitted PCA."""
        z = ((np.asarray(vec, dtype=float) - self.mean) @ self.comp.T) / self.scale
        out = np.zeros(self.k)
        out[:len(z)] = np.clip(z, -3.0, 3.0) / 3.0
        return out

    def fit_vectors(self, X):
        X = np.asarray(X, dtype=float)
        self.mean = X.mean(0)
        U, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        k = min(self.k, Vt.shape[0])
        self.comp = Vt[:k]
        self.scale = np.maximum(S[:k] / np.sqrt(max(len(X), 1)), 1e-6)
        return self

    def transform(self, question: str) -> np.ndarray:
        if question not in self._cache:
            x = np.asarray(self.embed_fn([question]), dtype=float)[0]
            z = ((x - self.mean) @ self.comp.T) / self.scale
            out = np.zeros(self.k)
            out[:len(z)] = np.clip(z, -3.0, 3.0) / 3.0
            self._cache[question] = out
        return self._cache[question]
