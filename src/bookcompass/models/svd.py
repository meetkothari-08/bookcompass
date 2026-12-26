"""Matrix factorisation with truncated SVD (the "PureSVD" method, Cremonesi et al., 2010)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

from bookcompass.models.base import Recommender


class SVD(Recommender):
    """Low-rank approximation of the user x book matrix: ``X ≈ U Σ Vᵀ``.

    Each book gets a vector of ``n_factors`` numbers (a row of ``V``) that
    summarises who reads it. A user's scores are their row projected into
    this space and back: ``score(u) = x_u · V · Vᵀ``. Only ``V`` is needed,
    so new users (e.g. someone who just picked a few books in the app) get
    recommendations without retraining.

    Parameters
    ----------
    n_factors : number of latent factors (rank of the approximation).
    """

    name = "SVD"

    def __init__(self, n_factors: int = 64, random_state: int = 42):
        self.n_factors = n_factors
        self.random_state = random_state

    def get_params(self) -> dict:
        return {"n_factors": self.n_factors}

    def fit(self, X: sp.csr_matrix) -> SVD:
        svd = TruncatedSVD(n_components=self.n_factors, random_state=self.random_state)
        svd.fit(X)
        self.V_ = svd.components_.T.astype(np.float32)  # n_items x n_factors
        self.singular_values_ = svd.singular_values_.astype(np.float32)
        # Book embeddings (scaled by singular values, unit length) for similarity and the Book Galaxy map.
        vectors = self.V_ * self.singular_values_
        self.item_embeddings_ = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
        return self

    def score(self, user_items: sp.csr_matrix) -> np.ndarray:
        return (user_items @ self.V_) @ self.V_.T

    def similar_items(self, item: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        sims = self.item_embeddings_ @ self.item_embeddings_[item]
        sims[item] = -np.inf
        top = np.argsort(-sims, kind="stable")[:k]
        return top, sims[top]
