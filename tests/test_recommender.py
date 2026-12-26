import numpy as np
import pandas as pd
import pytest

from bookcompass.galaxy import GENRE_LABELS, load_map, name_clusters
from bookcompass.recommender import DEFAULT_PARAMS, BookFilter, BookRecommender


@pytest.fixture
def rec(tiny_catalog):
    books, interactions = tiny_catalog
    params = dict(DEFAULT_PARAMS)
    params["SVD"] = {"n_factors": 4}
    galaxy = pd.DataFrame(
        {
            "work_id": range(30),
            "x": 0.0,
            "y": 0.0,
            "cluster": [0] * 15 + [1] * 15,
            "cluster_name": ["Author"] * 15 + ["Writer"] * 15,
            "genre": ["Author"] * 15 + ["Writer"] * 15,
        }
    )
    return BookRecommender(books=books, interactions=interactions, params=params, galaxy=galaxy)


def test_search_matches_all_words(rec):
    assert set(rec.search("novel bob")["work_id"]) == set(range(15, 30))
    assert rec.search("book 3")["title"].tolist() == ["Book 3", "Book 13"]  # in catalog (popularity) order
    assert rec.search("nothing like this").empty


@pytest.mark.parametrize("model", ["ItemKNN", "UserKNN", "SVD"])
def test_recommend_for_books(rec, model):
    out = rec.recommend_for_books([0, 1, 2], k=5, model=model)
    assert len(out) == 5
    assert not {0, 1, 2} & set(out["work_id"])
    assert (out["work_id"] < 15).all()
    assert set(out["because_you_liked"]) <= {"Book 0", "Book 1", "Book 2"}


def test_similar_books_reports_co_readers(rec):
    out = rec.similar_books(20, k=4)
    assert (out["work_id"] >= 15).all()
    assert (out["co_readers"] > 0).all()


def test_top_rated_bayesian_ordering(rec):
    out = rec.top_rated(k=10, min_ratings=1, prior_weight=10)
    assert out["bayesian_rating"].is_monotonic_decreasing
    # with a huge prior every book collapses towards the global mean
    flat = rec.top_rated(k=30, min_ratings=1, prior_weight=10**9)
    assert flat["bayesian_rating"].max() - flat["bayesian_rating"].min() < 1e-3


def test_empty_shelf_falls_back_to_most_read(rec):
    assert rec.recommend_for_books([], k=3)["work_id"].tolist() == [0, 1, 2]


def test_adventurousness_lowers_popularity(rec):
    calm = rec.recommend_for_books([0, 1], k=4, adventurousness=0.0)
    bold = rec.recommend_for_books([0, 1], k=4, adventurousness=0.9)
    assert not {0, 1} & set(bold["work_id"])
    assert bold["n_interactions"].mean() <= calm["n_interactions"].mean()


@pytest.mark.parametrize("strategy", ["least_misery", "average"])
def test_group_recommendation(rec, strategy):
    out = rec.recommend_for_group([[0, 1], [2, 3]], k=5, model="ItemKNN", strategy=strategy, min_quality=0)
    assert len(out) == 5
    assert not {0, 1, 2, 3} & set(out["work_id"])
    assert {"top_pct_0", "top_pct_1"} <= set(out.columns)
    assert (out[["top_pct_0", "top_pct_1"]] > 0).all().all()


def test_least_misery_protects_the_worst_off_member(rec):
    """Least misery's top pick must be at least as good for the *worst-served*
    member as the average strategy's top pick (that is what it optimises)."""
    members = [[0, 1, 2], [15, 16, 17]]
    lm = rec.recommend_for_group(members, k=3, model="SVD", strategy="least_misery", min_quality=0)
    avg = rec.recommend_for_group(members, k=3, model="SVD", strategy="average", min_quality=0)
    worst = lambda df: df[["top_pct_0", "top_pct_1"]].max(axis=1).iloc[0]  # noqa: E731
    assert worst(lm) <= worst(avg)


def test_group_quality_gate_excludes_disliked(rec):
    assert rec.recommend_for_group([[0], [15]], k=5, model="ItemKNN", min_quality=100).empty


def test_reading_dna(rec):
    dna = rec.reading_dna([0, 1, 20])
    assert dna["books"] == 3
    assert 0 <= dna["mainstream_score"] <= 100
    assert dna["median_year"] == 2000
    assert dna["neighbourhoods"] == pytest.approx({"Author": 2 / 3, "Writer": 1 / 3})


def test_name_clusters_uses_top_authors(tiny_catalog):
    books, _ = tiny_catalog
    names = name_clusters(books, np.array([0] * 15 + [1] * 15))
    assert names == {0: "Author", 1: "Writer"}


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
def test_default_filter_is_inactive_and_keeps_everything(rec):
    f = BookFilter()
    assert not f.active
    assert f.mask(rec).all()


def test_genre_filter(rec):
    mask = BookFilter(genres=["Writer"]).mask(rec)
    assert mask.tolist() == [False] * 15 + [True] * 15


def test_year_filter_excludes_missing_years(rec):
    rec.books.loc[3, "year"] = np.nan
    rec.books.loc[4, "year"] = 1850.0
    assert BookFilter().mask(rec)[3]  # inactive filter keeps unknown years
    keep = BookFilter(years=(1900, 2000)).mask(rec)
    assert not keep[3] and keep[4]  # lower bound 1900 means "1900 or earlier"
    assert not BookFilter(years=(1990, 1999)).mask(rec).any()


def test_rating_and_popularity_filters(rec):
    rated = BookFilter(min_rating=8).mask(rec)
    assert (rec.books.loc[rated, "avg_rating"] >= 8).all()
    gems = BookFilter(popularity="hidden_gems").mask(rec)
    assert (rec.popularity_pct[gems] <= 50).all()


@pytest.mark.parametrize("model", ["ItemKNN", "UserKNN", "SVD"])
def test_filtered_recommendations_only_return_allowed_books(rec, model):
    allowed = np.zeros(30, dtype=bool)
    allowed[[5, 6, 20]] = True
    out = rec.recommend_for_books([0, 1], k=10, model=model, allowed=allowed)
    assert set(out["work_id"]) <= {5, 6, 20}
    sim = rec.similar_books(2, k=10, model=model, allowed=allowed)
    assert set(sim["work_id"]) <= {5, 6, 20}
    club = rec.recommend_for_group([[0], [15]], k=10, model=model, min_quality=0, allowed=allowed)
    assert set(club["work_id"]) <= {5, 6, 20}
    assert set(rec.top_rated(10, 0, 0, allowed=allowed)["work_id"]) <= {5, 6, 20}
    assert rec.most_read(10, allowed)["work_id"].tolist() == [5, 6, 20]


def test_genre_list_and_lookup(rec):
    assert set(rec.genres()) == {"Author", "Writer"}
    assert rec.genre_of(20) == "Writer"


def test_committed_map_has_a_label_for_every_group():
    galaxy = load_map()
    if galaxy is None:
        pytest.skip("map not built")
    assert set(galaxy["cluster_name"]) <= set(GENRE_LABELS)
    assert galaxy["genre"].nunique() == galaxy["cluster"].nunique()
