"""Common interface for all recommenders."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import scipy.sparse as sp


class Recommender(ABC):
    """A top-N recommender trained on a binary user x item matrix.

    Subclasses implement :meth:`fit` and :meth:`score`. ``score`` takes rows of
    a user x item matrix, so it works both for users seen in training and for
    brand-new users described only by the books they picked ("fold-in").
    """

    name: str = "base"

    @abstractmethod
    def fit(self, X: sp.csr_matrix) -> Recommender:
        """Learn from a binary ``n_users x n_items`` CSR matrix."""

    @abstractmethod
    def score(self, user_items: sp.csr_matrix) -> np.ndarray:
        """Dense ``n_rows x n_items`` relevance scores (higher is better)."""

    def recommend(self, user_items: sp.csr_matrix, k: int = 10, exclude_seen: bool = True) -> np.ndarray:
        """Top-``k`` item indices for every row of ``user_items``, best first."""
        scores = np.asarray(self.score(user_items), dtype=np.float32)
        if exclude_seen:
            rows, cols = user_items.nonzero()
            scores[rows, cols] = -np.inf
        return top_k(scores, k)

    def similar_items(self, item: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Items most similar to ``item`` and their similarity. Optional."""
        raise NotImplementedError(f"{self.name} does not support item similarity")

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({params})"

    def get_params(self) -> dict:
        return {}


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Row-wise indices of the ``k`` largest values, sorted descending."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def single_row(items: list[int] | np.ndarray, n_items: int) -> sp.csr_matrix:
    """A 1 x n_items CSR row with ones at ``items`` (an anonymous user)."""
    items = np.unique(np.asarray(items, dtype=np.int64))
    data = np.ones(len(items), dtype=np.float32)
    return sp.csr_matrix((data, (np.zeros(len(items), dtype=np.int64), items)), shape=(1, n_items))
