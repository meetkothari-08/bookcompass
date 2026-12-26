"""User-based collaborative filtering with shrunk cosine similarity."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from bookcompass.models.base import Recommender, single_row


class UserKNN(Recommender):
    """ "Readers like you also read Y".

    The mirror image of :class:`~bookcompass.models.itemknn.ItemKNN`: instead
    of comparing books by their readers, it compares readers by their books.

    1. Similarity between a user u and every training user v is the cosine of
       their book vectors, with the same shrinkage term as Item-kNN::

           sim(u, v) = |I_u ∩ I_v| / (sqrt(|I_u|) * sqrt(|I_v|) + shrink)

    2. Keep the ``k`` most similar users (the neighbours).
    3. A book's score is the sum of the similarities of the neighbours who read it.

    Nothing is precomputed except the training matrix, so a brand-new user
    (a shelf picked in the app) is handled exactly like a training user.
    When a training user is scored, they are their own most similar
    neighbour, but that only adds books they already read, which are
    filtered out of the recommendations.

    Parameters
    ----------
    k : number of neighbours used per user.
    shrink : shrinkage constant (0 = plain cosine).
    """

    name = "UserKNN"

    def __init__(self, k: int = 100, shrink: float = 10.0):
        self.k = k
        self.shrink = shrink

    def get_params(self) -> dict:
        return {"k": self.k, "shrink": self.shrink}

    def fit(self, X: sp.csr_matrix) -> UserKNN:
        self.X_ = sp.csr_matrix(X, dtype=np.float32)
        self.user_norms_ = np.sqrt(np.asarray(self.X_.sum(axis=1)).ravel()).astype(np.float32)
        return self

    def score(self, user_items: sp.csr_matrix) -> np.ndarray:
        user_items = sp.csr_matrix(user_items, dtype=np.float32)
        # 1. similarity of each row to every training user (rows x n_users)
        overlap = (user_items @ self.X_.T).toarray()
        norms = np.sqrt(np.asarray(user_items.sum(axis=1)).ravel())
        sim = overlap / (np.outer(norms, self.user_norms_) + self.shrink + 1e-9)

        # 2. keep the k nearest neighbours of each row
        k = min(self.k, sim.shape[1])
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        rows = np.repeat(np.arange(sim.shape[0]), k)
        weights = sp.csr_matrix(
            (np.take_along_axis(sim, top, axis=1).ravel(), (rows, top.ravel())), shape=sim.shape
        )

        # 3. score books by the similarity-weighted votes of the neighbours
        return np.asarray((weights @ self.X_).todense())

    def similar_items(self, item: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Books read by readers similar to a reader of ``item`` (scored as a one-book user)."""
        scores = self.score(single_row([item], self.X_.shape[1]))[0]
        scores[item] = -np.inf
        top = np.argsort(-scores, kind="stable")[:k]
        return top, scores[top]
