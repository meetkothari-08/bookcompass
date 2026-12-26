import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp


@pytest.fixture
def block_matrix() -> sp.csr_matrix:
    """60 users x 30 items with two clear taste clusters.

    Users 0-29 read only from items 0-14, users 30-59 only from items 15-29,
    each user reading 6 random items of their cluster.
    """
    rng = np.random.default_rng(0)
    rows, cols = [], []
    for u in range(60):
        offset = 0 if u < 30 else 15
        items = rng.choice(15, size=6, replace=False) + offset
        rows += [u] * 6
        cols += items.tolist()
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(60, 30))


@pytest.fixture
def tiny_catalog(block_matrix):
    """Books + interactions frames matching ``block_matrix``."""
    coo = block_matrix.tocoo()
    interactions = pd.DataFrame(
        {"user_id": coo.row + 1000, "work_id": coo.col, "rating": (coo.col % 11).astype("int8")}
    )
    counts = interactions.groupby("work_id").size()
    explicit = interactions[interactions["rating"] > 0]
    books = pd.DataFrame(
        {
            "work_id": np.arange(30),
            "title": [f"Book {i}" if i < 15 else f"Novel {i}" for i in range(30)],
            "author": ["Ann Author" if i < 15 else "Bob Writer" for i in range(30)],
            "publisher": "Pub",
            "isbn": [f"{i:010d}" for i in range(30)],
            "image_url": "",
            "year": 2000.0,
            "n_editions": 1,
            "n_interactions": counts.reindex(range(30), fill_value=0).to_numpy(),
            "n_ratings": explicit.groupby("work_id").size().reindex(range(30), fill_value=0).to_numpy(),
            "avg_rating": explicit.groupby("work_id")["rating"].mean().reindex(range(30)).to_numpy(),
        }
    )
    return books, interactions
