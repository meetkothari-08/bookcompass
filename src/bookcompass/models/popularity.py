"""Most-popular baseline: recommend the books with the most readers."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from bookcompass.models.base import Recommender


class Popularity(Recommender):
    """Non-personalised baseline. Every user gets the same ranking.

    Any model worth deploying has to beat this; on long-tail data such as
    Book-Crossing it is a surprisingly strong baseline.
    """

    name = "Popularity"

    def fit(self, X: sp.csr_matrix) -> Popularity:
        self.item_counts_ = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, user_items: sp.csr_matrix) -> np.ndarray:
        return np.broadcast_to(self.item_counts_, (user_items.shape[0], len(self.item_counts_))).copy()
