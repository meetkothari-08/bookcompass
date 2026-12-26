"""Serendipity control: trade a little accuracy for less obvious books.

Collaborative filtering has a strong popularity bias: bestsellers co-occur with
everything, so they show up in everyone's list. ``novelty_rerank`` re-scores
each user's top candidates as::

    final = (1 − a) · relevance + a · (1 − popularity)

where both terms are scaled to [0, 1] (popularity on a log scale) and ``a`` is
the user's *adventurousness*. ``a = 0`` keeps the model's ranking unchanged;
larger values surface hidden gems from further down the long tail.
``bookcompass.experiments --tradeoff`` measures what this costs in accuracy.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from bookcompass.models.base import Recommender, top_k


def log_popularity(X: sp.csr_matrix) -> np.ndarray:
    """Per-item popularity on a log scale, normalised to [0, 1]."""
    counts = np.asarray(X.sum(axis=0)).ravel()
    return (np.log1p(counts) / np.log1p(max(counts.max(), 1))).astype(np.float32)


def novelty_rerank(
    scores: np.ndarray, popularity: np.ndarray, adventurousness: float, pool: int = 100
) -> np.ndarray:
    """Re-score each row's ``pool`` best candidates; everything else is pushed
    to ``-inf``.

    Relevance is rank-based (1 for the best candidate, falling linearly), so
    the trade-off behaves the same whatever the scale of the model's scores.
    Only candidates with a positive score are eligible: an item the model has
    no evidence for never gets promoted just for being obscure.
    """
    a = float(np.clip(adventurousness, 0.0, 1.0))
    if a == 0.0:
        return scores
    pool = min(pool, scores.shape[1])
    cand = np.argpartition(-scores, pool - 1, axis=1)[:, :pool]
    s = np.take_along_axis(scores, cand, axis=1).astype(np.float32)
    eligible = np.isfinite(s) & (s > 0)
    # rank among eligible candidates: 0 = best
    order = np.argsort(np.where(eligible, -s, np.inf), axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(pool)[None, :].repeat(len(s), axis=0), axis=1)
    n_eligible = np.maximum(eligible.sum(axis=1, keepdims=True), 1)
    relevance = 1.0 - rank / n_eligible
    final = (1 - a) * relevance + a * (1 - popularity[cand])
    final[~eligible] = -np.inf
    out = np.full(scores.shape, -np.inf, dtype=np.float32)
    np.put_along_axis(out, cand, final.astype(np.float32), axis=1)
    return out


class NoveltyReranked(Recommender):
    """Wrap any recommender with :func:`novelty_rerank` so it can be evaluated
    with the standard metrics."""

    def __init__(self, base: Recommender, adventurousness: float = 0.3, pool: int = 100):
        self.base = base
        self.adventurousness = adventurousness
        self.pool = pool
        self.name = f"{base.name}+novelty"

    def get_params(self) -> dict:
        return {**self.base.get_params(), "adventurousness": self.adventurousness}

    def fit(self, X: sp.csr_matrix) -> NoveltyReranked:
        self.base.fit(X)
        self.popularity_ = log_popularity(X)
        return self

    def score(self, user_items: sp.csr_matrix) -> np.ndarray:
        return self.base.score(user_items)

    def recommend(self, user_items: sp.csr_matrix, k: int = 10, exclude_seen: bool = True) -> np.ndarray:
        scores = np.asarray(self.base.score(user_items), dtype=np.float32)
        if exclude_seen:
            rows, cols = user_items.nonzero()
            scores[rows, cols] = -np.inf
        return top_k(novelty_rerank(scores, self.popularity_, self.adventurousness, self.pool), k)
