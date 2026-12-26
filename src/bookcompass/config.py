"""Project-wide paths and default parameters."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_FILES = {
    "books": "Books.csv",
    "users": "Users.csv",
    "ratings": "Ratings.csv",
}
PROCESSED_FILES = {
    "interactions": "interactions.csv.gz",
    "books": "books.csv.gz",
}

# k-core thresholds: keep users with >= MIN_USER_INTERACTIONS and books with
# >= MIN_ITEM_INTERACTIONS, applied iteratively until both hold.
MIN_USER_INTERACTIONS = 5
MIN_ITEM_INTERACTIONS = 10

# The dataset was collected in 2004; anything later is a data-entry error.
MAX_VALID_YEAR = 2006

RANDOM_SEED = 42
TEST_FRACTION = 0.2
TOP_K = 10
