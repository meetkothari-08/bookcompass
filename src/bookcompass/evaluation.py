"""Offline evaluation: train/test splitting and top-N ranking metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from bookcompass.models.base import Recommender


def train_test_split_per_user(
    X: sp.csr_matrix, test_fraction: float = 0.2, seed: int = 42
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Hold out a random ``test_fraction`` of every user's interactions
    (at least one), so every user appears in both train and test.

    Book-Crossing has no timestamps, so a temporal split is not possible.
    """
    X = sp.csr_matrix(X)
    rng = np.random.default_rng(seed)
    counts = np.diff(X.indptr)
    rows = np.repeat(np.arange(X.shape[0]), counts)
    # rank of each interaction within its user under a random permutation
    order = np.lexsort((rng.random(X.nnz), rows))
    rank = np.empty(X.nnz, dtype=np.int64)
    rank[order] = np.arange(X.nnz) - np.repeat(X.indptr[:-1], counts)
    n_test = np.maximum(1, np.round(test_fraction * counts)).astype(np.int64)
    n_test = np.minimum(n_test, counts - 1)  # always keep >= 1 item for training
    is_test = rank < n_test[rows]

    def subset(mask: np.ndarray) -> sp.csr_matrix:
        return sp.csr_matrix((X.data[mask], (rows[mask], X.indices[mask])), shape=X.shape)

    return subset(~is_test), subset(is_test)


def ranking_metrics(recs: np.ndarray, test: sp.csr_matrix) -> pd.DataFrame:
    """Per-user Precision@k, Recall@k, NDCG@k and HitRate@k.

    ``recs`` is ``n_users x k`` (item indices, best first); ``test`` holds the
    held-out items of the same users. Users with no test items are dropped.
    """
    test = sp.csr_matrix(test)
    k = recs.shape[1]
    n_test = np.diff(test.indptr)
    hits = np.asarray(test[np.arange(recs.shape[0])[:, None], recs].todense()) > 0

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits * discounts).sum(axis=1)
    ideal = np.cumsum(discounts)[np.clip(np.minimum(n_test, k) - 1, 0, None)]
    n_hits = hits.sum(axis=1)
    df = pd.DataFrame(
        {
            f"precision@{k}": n_hits / k,
            f"recall@{k}": n_hits / np.maximum(np.minimum(n_test, k), 1),
            f"ndcg@{k}": dcg / ideal,
            f"hit_rate@{k}": (n_hits > 0).astype(float),
        }
    )
    return df[n_test > 0].reset_index(drop=True)


def beyond_accuracy(recs: np.ndarray, item_popularity: np.ndarray, n_users: int) -> dict[str, float]:
    """Catalog coverage (share of books ever recommended) and novelty (mean
    self-information ``-log2(p_i)`` of recommended books; higher = less obvious)."""
    p = np.clip(item_popularity / n_users, 1e-12, None)
    return {
        "coverage": len(np.unique(recs)) / len(item_popularity),
        "novelty": float(-np.log2(p[recs]).mean()),
    }


def evaluate(
    model: Recommender, train: sp.csr_matrix, test: sp.csr_matrix, k: int = 10, batch_size: int = 2048
) -> tuple[dict[str, float], pd.DataFrame]:
    """Score users in batches, excluding their training items.

    Returns aggregate metrics (with 95% confidence half-widths) and the
    per-user metric table.
    """
    users = np.flatnonzero(np.diff(test.indptr) > 0)
    recs = np.vstack(
        [model.recommend(train[users[i : i + batch_size]], k=k) for i in range(0, len(users), batch_size)]
    )
    per_user = ranking_metrics(recs, test[users])
    per_user.insert(0, "user", users)
    summary: dict[str, float] = {}
    for col in per_user.columns[1:]:
        summary[col] = float(per_user[col].mean())
        summary[f"{col}_ci95"] = float(1.96 * per_user[col].std(ddof=1) / np.sqrt(len(per_user)))
    popularity = np.asarray(train.sum(axis=0)).ravel()
    summary.update(beyond_accuracy(recs, popularity, train.shape[0]))
    return summary, per_user
