"""Item-based collaborative filtering with shrunk cosine similarity."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from bookcompass.models.base import Recommender


class ItemKNN(Recommender):
    """ "Readers who liked X also liked Y".

    Similarity between items i and j is the cosine of their reader vectors,
    with a shrinkage term that damps similarities supported by only a few
    co-readers (Koren, 2008)::

        sim(i, j) = |U_i ∩ U_j| / (sqrt(|U_i|) * sqrt(|U_j|) + shrink)

    Only the ``k`` nearest neighbours of each item are kept, which both
    regularises the model and keeps the similarity matrix sparse. The full
    item x item matrix is never materialised; it is computed block by block.

    Parameters
    ----------
    k : number of neighbours kept per item.
    shrink : shrinkage constant (0 = plain cosine).
    block_size : items processed per block (memory / speed trade-off).
    """

    name = "ItemKNN"

    def __init__(self, k: int = 100, shrink: float = 10.0, block_size: int = 512):
        self.k = k
        self.shrink = shrink
        self.block_size = block_size

    def get_params(self) -> dict:
        return {"k": self.k, "shrink": self.shrink}

    def fit(self, X: sp.csr_matrix) -> ItemKNN:
        X = sp.csc_matrix(X, dtype=np.float32)
        n_items = X.shape[1]
        norms = np.sqrt(np.asarray(X.sum(axis=0)).ravel()).astype(np.float32)
        Xt = X.T.tocsr()
        k = min(self.k, n_items - 1)

        rows, cols, vals = [], [], []
        for start in range(0, n_items, self.block_size):
            stop = min(start + self.block_size, n_items)
            co = (Xt @ X[:, start:stop]).toarray()  # n_items x block co-occurrence counts
            sim = co / (np.outer(norms, norms[start:stop]) + self.shrink + 1e-9)
            sim[np.arange(start, stop), np.arange(stop - start)] = 0.0  # no self-similarity
            top = np.argpartition(-sim, k - 1, axis=0)[:k]  # k x block
            top_vals = np.take_along_axis(sim, top, axis=0)
            keep = top_vals > 0
            rows.append(top[keep])
            cols.append(np.broadcast_to(np.arange(start, stop), top.shape)[keep])
            vals.append(top_vals[keep])

        # W[i, j] = similarity of item i to item j, for i among j's neighbours.
        self.W_ = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_items, n_items),
            dtype=np.float32,
        )
        self.Wc_ = self.W_.tocsc()
        return self

    def score(self, user_items: sp.csr_matrix) -> np.ndarray:
        return np.asarray((user_items @ self.W_).todense())

    def similar_items(self, item: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        col = self.Wc_[:, item]
        order = np.argsort(-col.data, kind="stable")[:k]
        return col.indices[order], col.data[order]
