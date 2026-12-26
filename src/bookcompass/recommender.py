"""High-level recommendation service used by the Streamlit app.

Wraps the processed data and the trained models behind a small API that
speaks in book ids and returns tidy DataFrames ready to display.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

from bookcompass import config
from bookcompass.data import load_processed, to_csr
from bookcompass.galaxy import load_map
from bookcompass.models import MODELS, Recommender
from bookcompass.models.base import single_row, top_k
from bookcompass.rerank import log_popularity, novelty_rerank

DEFAULT_PARAMS: dict[str, dict] = {
    "Popularity": {},
    "ItemKNN": {"k": 10, "shrink": 10},
    "UserKNN": {"k": 100, "shrink": 10},
    "SVD": {"n_factors": 256},
}
DISPLAY_COLUMNS = [
    "work_id",
    "title",
    "author",
    "year",
    "publisher",
    "isbn",
    "image_url",
    "n_interactions",
    "n_ratings",
    "avg_rating",
]


def load_best_params(path: Path = config.REPORTS_DIR / "best_params.json") -> dict[str, dict]:
    """Hyperparameters chosen by ``bookcompass.experiments``, falling back to defaults."""
    params = {name: dict(p) for name, p in DEFAULT_PARAMS.items()}
    if Path(path).exists():
        params.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return params


YEAR_MIN, YEAR_MAX = 1900, 2004  # slider bounds; 1900 means "1900 or earlier"
POPULARITY_BANDS = {
    "any": (0.0, 100.0),
    "bestsellers": (90.0, 100.0),  # top 10% most-read
    "hidden_gems": (0.0, 50.0),  # less read than the median book
}


@dataclass
class BookFilter:
    """Catalogue filters shared by every list in the app.

    Each filter is off at its default value, so ``BookFilter()`` keeps every
    book. When a filter is on, books with missing data for it (no year, no
    ratings) are excluded.
    """

    genres: list[str] = field(default_factory=list)
    years: tuple[int, int] = (YEAR_MIN, YEAR_MAX)
    min_rating: float = 0.0
    popularity: str = "any"

    @property
    def active(self) -> bool:
        return self != BookFilter()

    def mask(self, rec: BookRecommender) -> np.ndarray:
        """Boolean array over ``work_id``: True = the book passes every filter."""
        books = rec.books
        keep = np.ones(len(books), dtype=bool)
        if self.genres and rec.galaxy is not None:
            keep &= rec.galaxy["genre"].isin(self.genres).to_numpy()
        lo, hi = self.years
        if (lo, hi) != (YEAR_MIN, YEAR_MAX):
            year = books["year"].to_numpy()
            low_ok = year >= lo if lo > YEAR_MIN else np.isfinite(year)
            keep &= low_ok & (year <= hi)
        if self.min_rating > 0:
            keep &= (books["avg_rating"] >= self.min_rating).to_numpy()
        if self.popularity != "any":
            p_lo, p_hi = POPULARITY_BANDS[self.popularity]
            keep &= (rec.popularity_pct >= p_lo) & (rec.popularity_pct <= p_hi)
        return keep


@dataclass
class BookRecommender:
    books: pd.DataFrame
    interactions: pd.DataFrame
    params: dict[str, dict]
    galaxy: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        self.books = self.books.sort_values("work_id").reset_index(drop=True)
        self.X, self.user_ids = to_csr(self.interactions, len(self.books))
        self._Xc = sp.csc_matrix(self.X)  # column format: fast "who read book i" lookups
        self._models: dict[str, Recommender] = {}
        explicit = self.interactions.loc[self.interactions["rating"] > 0, "rating"]
        self.global_mean_rating = float(explicit.mean())
        self._search_text = (self.books["title"] + " " + self.books["author"]).str.lower()
        self.popularity = log_popularity(self.X)
        # popularity percentile of each book (0 = least read, 100 = most read)
        self.popularity_pct = self.books["n_interactions"].rank(pct=True).to_numpy() * 100
        if self.galaxy is not None:
            self.galaxy = self.galaxy.sort_values("work_id").reset_index(drop=True)

    @classmethod
    def from_processed(
        cls,
        processed_dir: Path = config.PROCESSED_DIR,
        params_path: Path = config.REPORTS_DIR / "best_params.json",
    ) -> BookRecommender:
        interactions, books = load_processed(processed_dir)
        return cls(
            books=books,
            interactions=interactions,
            params=load_best_params(params_path),
            galaxy=load_map(processed_dir / "book_map.csv.gz"),
        )

    # ------------------------------------------------------------------ #
    # Models
    # ------------------------------------------------------------------ #
    def model(self, name: str) -> Recommender:
        """Train (once) and return the named model on all interactions."""
        if name not in self._models:
            self._models[name] = MODELS[name](**self.params.get(name, {})).fit(self.X)
        return self._models[name]

    # ------------------------------------------------------------------ #
    # Lookup
    # ------------------------------------------------------------------ #
    def search(self, query: str, limit: int = 20) -> pd.DataFrame:
        """Books whose title or author contains every word of ``query``,
        most popular first."""
        words = query.lower().split()
        mask = np.ones(len(self.books), dtype=bool)
        for w in words:
            mask &= self._search_text.str.contains(w, regex=False).to_numpy()
        return self.books.loc[mask, DISPLAY_COLUMNS].head(limit).reset_index(drop=True)

    def label(self, work_id: int) -> str:
        b = self.books.loc[work_id]
        return f"{b['title']} — {b['author']}"

    # ------------------------------------------------------------------ #
    # Recommendations
    # ------------------------------------------------------------------ #
    def genres(self) -> list[str]:
        """Genre labels available for filtering, most-read first."""
        if self.galaxy is None:
            return []
        reads = self.galaxy.assign(n=self.books["n_interactions"]).groupby("genre")["n"].sum()
        return reads.sort_values(ascending=False).index.tolist()

    def genre_of(self, work_id: int) -> str | None:
        return None if self.galaxy is None else self.galaxy.at[int(work_id), "genre"]

    def top_rated(
        self, k: int = 10, min_ratings: int = 20, prior_weight: int = 50, allowed: np.ndarray | None = None
    ) -> pd.DataFrame:
        """Best-rated books by Bayesian average (IMDb-style weighted rating).

        Shrinks each book's mean rating towards the global mean in proportion
        to how few ratings it has, so a book rated 10 by three people does not
        outrank one rated 9.1 by four hundred::

            score = (v·R + m·C) / (v + m)
        """
        b = self.books.assign(bayesian_rating=self._bayesian_rating(prior_weight))
        b = b[(b["n_ratings"] >= min_ratings) & self._allowed(allowed)]
        return (
            b.sort_values("bayesian_rating", ascending=False)
            .head(k)[[*DISPLAY_COLUMNS, "bayesian_rating"]]
            .reset_index(drop=True)
        )

    def most_read(self, k: int = 10, allowed: np.ndarray | None = None) -> pd.DataFrame:
        books = self.books[self._allowed(allowed)]
        return books.nsmallest(k, "work_id")[DISPLAY_COLUMNS].reset_index(drop=True)

    def similar_books(
        self, work_id: int, k: int = 10, model: str = "ItemKNN", allowed: np.ndarray | None = None
    ) -> pd.DataFrame:
        """Books most similar to ``work_id`` under the given model.

        With a filter, all of the model's neighbours are ranked and the first
        ``k`` that pass are returned (Item-kNN keeps only a few neighbours per
        book, so a strict filter can return fewer than ``k``)."""
        n = len(self.books) - 1 if allowed is not None else k
        items, sims = self.model(model).similar_items(int(work_id), n)
        if allowed is not None:
            keep = allowed[items]
            items, sims = items[keep][:k], sims[keep][:k]
        out = self.books.loc[items, DISPLAY_COLUMNS].reset_index(drop=True)
        out["similarity"] = sims
        out["co_readers"] = self._co_readers(int(work_id), items)
        return out

    def recommend_for_books(
        self,
        liked: list[int],
        k: int = 10,
        model: str = "ItemKNN",
        adventurousness: float = 0.0,
        allowed: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Personalised recommendations for an anonymous reader who liked
        ``liked`` (fold-in: no retraining needed). Each recommendation is
        explained by the liked book that contributes most to its score.

        ``adventurousness`` in [0, 1] trades relevance for less popular books
        (see :mod:`bookcompass.rerank`)."""
        if not liked:
            return self.most_read(k, allowed)
        row = single_row(liked, len(self.books))
        scores = np.asarray(self.model(model).score(row), dtype=np.float32)
        scores[0, row.indices] = -np.inf
        if allowed is not None:
            scores[0, ~allowed] = -np.inf
        scores = novelty_rerank(scores, self.popularity, adventurousness)
        items = top_k(scores, k)[0]
        items = items[np.isfinite(scores[0, items])]  # a strict filter may leave fewer than k
        out = self.books.loc[items, DISPLAY_COLUMNS].reset_index(drop=True)
        out["score"] = scores[0, items]
        out["because_you_liked"] = [self.books.at[i, "title"] for i in self._explain(liked, items)]
        return out

    def recommend_for_group(
        self,
        members: list[list[int]],
        k: int = 10,
        model: str = "SVD",
        strategy: str = "least_misery",
        min_quality: float = 6.5,
        allowed: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Book-club picks for several readers at once.

        Each member's scores are turned into percentile ranks over the whole
        catalogue (1.0 = their single best match). The group score is the
        **minimum** across members ("least misery": a pick nobody will hate)
        or the **mean** ("average": maximise total happiness), the two
        classic group-recommendation strategies. Books any member already has
        are excluded, as are widely disliked books (Bayesian rating below
        ``min_quality``). Adds a ``top_pct_i`` column per member: the pick is
        in that member's top X% of the catalogue.
        """
        members = [m for m in members if m]
        if not members:
            return self.most_read(k, allowed)
        rows = sp.vstack([single_row(m, len(self.books)) for m in members]).tocsr()
        scores = np.asarray(self.model(model).score(rows), dtype=np.float64)
        pct = rankdata(scores, axis=1) / scores.shape[1]
        group = pct.min(axis=0) if strategy == "least_misery" else pct.mean(axis=0)
        group = group + 1e-3 * pct.mean(axis=0)  # break ties between equally-fair picks
        group[np.unique(rows.indices)] = -np.inf
        group[self._bayesian_rating() < min_quality] = -np.inf
        if allowed is not None:
            group[~allowed] = -np.inf
        items = top_k(group[None, :], k)[0]
        items = items[np.isfinite(group[items])]  # never return excluded books
        out = self.books.loc[items, DISPLAY_COLUMNS].reset_index(drop=True)
        for i in range(len(members)):
            out[f"top_pct_{i}"] = np.maximum(np.round(100 * (1 - pct[i, items]), 1), 0.1)
        return out

    def _bayesian_rating(self, prior_weight: int = 50) -> np.ndarray:
        v = self.books["n_ratings"].to_numpy()
        R = self.books["avg_rating"].fillna(self.global_mean_rating).to_numpy()
        return (v * R + prior_weight * self.global_mean_rating) / np.maximum(v + prior_weight, 1e-9)

    def reading_dna(self, liked: list[int]) -> dict:
        """Data-driven profile of a shelf: how mainstream it is, its era, and
        which Book Galaxy neighbourhoods it lives in."""
        liked = [int(i) for i in liked]
        shelf = self.books.loc[liked]
        dna = {
            "books": len(liked),
            "mainstream_score": float(np.mean(self.popularity_pct[liked])),
            "median_year": None if shelf["year"].isna().all() else int(shelf["year"].median()),
            "avg_rating": None if shelf["avg_rating"].isna().all() else float(shelf["avg_rating"].mean()),
            "neighbourhoods": {},
        }
        if self.galaxy is not None:
            counts = self.galaxy.loc[liked, "genre"].value_counts(normalize=True)
            dna["neighbourhoods"] = {name: float(share) for name, share in counts.items()}
        return dna

    # ------------------------------------------------------------------ #
    def _allowed(self, allowed: np.ndarray | None) -> np.ndarray:
        return np.ones(len(self.books), dtype=bool) if allowed is None else allowed

    def _co_readers(self, item: int, others: np.ndarray) -> np.ndarray:
        col = self._Xc[:, [item]]
        return np.asarray((col.T @ self._Xc[:, others]).todense()).ravel().astype(int)

    def _explain(self, liked: list[int], items: np.ndarray) -> np.ndarray:
        """For every recommended item, the liked book it shares the most
        readers with (normalised by popularity, i.e. cosine similarity)."""
        liked = np.asarray(liked)
        co = np.asarray((self._Xc[:, liked].T @ self._Xc[:, items]).todense(), dtype=np.float32)
        norms = np.sqrt(np.asarray(self._Xc.sum(axis=0)).ravel())
        cos = co / (np.outer(norms[liked], norms[items]) + 1e-9)
        return liked[cos.argmax(axis=0)]
