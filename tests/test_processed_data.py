"""Integrity checks on the committed processed dataset."""

import pytest

from bookcompass import config
from bookcompass.data import load_processed

pytestmark = pytest.mark.skipif(
    not (config.PROCESSED_DIR / config.PROCESSED_FILES["books"]).exists(),
    reason="processed data not built",
)


@pytest.fixture(scope="module")
def processed():
    return load_processed()


def test_schema(processed):
    interactions, books = processed
    assert list(interactions.columns) == ["user_id", "work_id", "rating"]
    assert {"work_id", "title", "author", "isbn", "n_interactions", "avg_rating"} <= set(books.columns)


def test_ids_are_consistent(processed):
    interactions, books = processed
    assert books["work_id"].tolist() == list(range(len(books)))
    assert interactions["work_id"].between(0, len(books) - 1).all()
    assert not interactions.duplicated(["user_id", "work_id"]).any()
    assert interactions["rating"].between(0, 10).all()


def test_kcore_thresholds_hold(processed):
    interactions, books = processed
    assert interactions.groupby("user_id").size().min() >= config.MIN_USER_INTERACTIONS
    assert interactions.groupby("work_id").size().min() >= config.MIN_ITEM_INTERACTIONS
    counts = interactions.groupby("work_id").size()
    assert (books.set_index("work_id")["n_interactions"] == counts).all()
