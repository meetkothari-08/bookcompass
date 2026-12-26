"""Load, clean and filter the raw Book-Crossing CSVs into a modelling-ready dataset.

The raw data has several quality problems this module deals with explicitly:

* A handful of rows in ``Books.csv`` are shifted one column to the left
  (the author is glued onto the title), which pushes the publisher into the
  year column.
* Publication years of 0 or in the future, and user ages of 0 or 244.
* ~10% of ratings point at ISBNs that are not in the books table.
* The same book appears under many ISBNs (hardcover, paperback, reprints).
  Ratings are therefore aggregated to a *work* (normalised title + author), so
  that a reader of the paperback and a reader of the hardcover count as having
  read the same book.
* Ratings of 0 are *implicit* interactions (the user interacted with the book
  but gave no score). They make up 62% of the data. For top-N recommendation
  they are kept as positive signal; explicit 1-10 scores are kept alongside for
  average-rating statistics.
"""

from __future__ import annotations

import argparse
import html
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from bookcompass import config

log = logging.getLogger(__name__)

_NON_ALNUM = re.compile(r"[^a-z0-9]")
_NON_ALPHA = re.compile(r"[^a-z]")
_PARENS = re.compile(r"\(.*?\)|\[.*?\]")
_ISBN_CHARS = re.compile(r"[^0-9X]")


# --------------------------------------------------------------------------- #
# Raw loading
# --------------------------------------------------------------------------- #
def load_raw(raw_dir: Path = config.RAW_DIR) -> dict[str, pd.DataFrame]:
    """Read the three raw CSVs. Every column is read as string to avoid
    pandas mangling ISBNs with leading zeros or a trailing ``X``."""
    raw_dir = Path(raw_dir)
    missing = [f for f in config.RAW_FILES.values() if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw files in {raw_dir}: {missing}. See data/README.md for download instructions."
        )
    return {
        name: pd.read_csv(raw_dir / fname, dtype=str, keep_default_na=False, na_values=[""])
        for name, fname in config.RAW_FILES.items()
    }


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #
def normalize_isbn(isbn: pd.Series) -> pd.Series:
    """Upper-case and strip everything that is not a digit or ``X``."""
    return isbn.fillna("").str.upper().str.replace(_ISBN_CHARS, "", regex=True)


def fix_text(text: str) -> str:
    """Undo HTML escaping and the UTF-8-read-as-Latin-1 mojibake common in this
    dataset (``"cÃ¡liz"`` -> ``"cáliz"``). Strings that cannot be repaired are
    returned unchanged."""
    text = html.unescape(str(text))
    if "Ã" in text or "Â" in text:
        try:
            text = text.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return text.replace('\\"', '"').strip()


def title_key(title: str) -> str:
    """Normalised title used to merge editions: lowercase, drop bracketed
    series/format info such as ``(Paperback)`` or ``(Book 3)``, keep alnum."""
    title = fix_text(title).lower()
    return _NON_ALNUM.sub("", _PARENS.sub("", title))


def author_key(author: str) -> str:
    """``"J. K. Rowling"`` and ``"J.K. Rowling"`` both become ``"jkrowling"``."""
    return _NON_ALPHA.sub("", fix_text(author).lower())


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def repair_shifted_rows(books: pd.DataFrame) -> pd.DataFrame:
    """Fix rows where the author was merged into the title (``Title";Author"``),
    shifting every following field one column to the left."""
    books = books.copy()
    year = books["Year-Of-Publication"].fillna("")
    bad = ~year.str.fullmatch(r"\d+") & books["Book-Title"].str.contains(r'";', regex=False, na=False)
    if bad.any():
        idx = books.index[bad]
        split = books.loc[idx, "Book-Title"].str.split('";', n=1, expand=True)
        cols = [
            "Book-Author",
            "Year-Of-Publication",
            "Publisher",
            "Image-URL-S",
            "Image-URL-M",
            "Image-URL-L",
        ]
        shifted = books.loc[
            idx, ["Book-Author", "Year-Of-Publication", "Publisher", "Image-URL-S", "Image-URL-M"]
        ]
        books.loc[idx, cols[1:]] = shifted.to_numpy()
        books.loc[idx, "Book-Title"] = split[0].str.strip(' "\\')
        books.loc[idx, "Book-Author"] = split[1].str.strip(' "\\')
        log.info("Repaired %d column-shifted book rows", int(bad.sum()))
    return books


def clean_books(books: pd.DataFrame) -> pd.DataFrame:
    """Return tidy book metadata, one row per ISBN, with a ``work_key``."""
    books = repair_shifted_rows(books)
    out = pd.DataFrame(
        {
            "isbn": normalize_isbn(books["ISBN"]),
            "title": books["Book-Title"].fillna("").map(fix_text),
            "author": books["Book-Author"].fillna("Unknown").map(fix_text),
            "year": pd.to_numeric(books["Year-Of-Publication"], errors="coerce"),
            "publisher": books["Publisher"].fillna("Unknown").map(fix_text),
            "image_url": books["Image-URL-L"].fillna(books["Image-URL-M"]),
        }
    )
    out.loc[(out["year"] < 1000) | (out["year"] > config.MAX_VALID_YEAR), "year"] = np.nan
    shouting = out["author"].str.isupper()  # "J.R.R. TOLKIEN" -> "J.R.R. Tolkien"
    out.loc[shouting, "author"] = out.loc[shouting, "author"].str.title()
    out = out[(out["isbn"] != "") & (out["title"] != "")]
    out = out.drop_duplicates("isbn")
    out["work_key"] = out["title"].map(title_key) + "|" + out["author"].map(author_key)
    return out.reset_index(drop=True)


def clean_users(users: pd.DataFrame) -> pd.DataFrame:
    """User id, plausible age (5-100, else NaN) and country parsed from location."""
    age = pd.to_numeric(users["Age"], errors="coerce")
    age = age.where(age.between(5, 100))
    country = (
        users["Location"]
        .fillna("")
        .str.split(",")
        .str[-1]
        .str.strip()
        .str.lower()
        .replace({"": np.nan, "n/a": np.nan})
    )
    return pd.DataFrame(
        {"user_id": pd.to_numeric(users["User-ID"]).astype("int64"), "age": age, "country": country}
    )


def clean_ratings(ratings: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    """Attach each rating to a work and collapse duplicates.

    If a user interacted with several editions of the same work, the highest
    rating is kept (so an explicit score wins over an implicit 0).
    """
    r = pd.DataFrame(
        {
            "user_id": pd.to_numeric(ratings["User-ID"]).astype("int64"),
            "isbn": normalize_isbn(ratings["ISBN"]),
            "rating": pd.to_numeric(ratings["Book-Rating"]).astype("int8"),
        }
    )
    n_raw = len(r)
    r = r.merge(books[["isbn", "work_key"]], on="isbn", how="inner")
    log.info("Kept %d / %d ratings with a known ISBN (%.1f%%)", len(r), n_raw, 100 * len(r) / n_raw)
    r = (
        r.sort_values("rating", ascending=False)
        .drop_duplicates(["user_id", "work_key"])
        .reset_index(drop=True)
    )
    return r


def kcore_filter(
    df: pd.DataFrame, min_user: int, min_item: int, user_col: str = "user_id", item_col: str = "work_key"
) -> pd.DataFrame:
    """Iteratively drop users / items below the interaction thresholds until
    every remaining user has >= ``min_user`` and every item >= ``min_item``."""
    while True:
        user_counts = df[user_col].map(df[user_col].value_counts())
        item_counts = df[item_col].map(df[item_col].value_counts())
        keep = (user_counts >= min_user) & (item_counts >= min_item)
        if keep.all():
            return df.reset_index(drop=True)
        df = df[keep]


def build_catalog(books: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """One row per work with display metadata and rating statistics.

    The display title / author / cover come from the most-interacted ISBN of
    the work. ``work_id`` is a contiguous integer id ordered by popularity.
    """
    isbn_counts = ratings.groupby("isbn").size().rename("isbn_count")
    meta = (
        books[books["work_key"].isin(ratings["work_key"].unique())]
        .merge(isbn_counts, left_on="isbn", right_index=True, how="left")
        .fillna({"isbn_count": 0})
        .sort_values("isbn_count", ascending=False)
    )
    first = meta.drop_duplicates("work_key").set_index("work_key")
    year = meta.groupby("work_key")["year"].min()  # first publication year
    n_editions = meta.groupby("work_key")["isbn"].nunique()

    explicit = ratings[ratings["rating"] > 0]
    stats = pd.DataFrame(
        {
            "n_interactions": ratings.groupby("work_key").size(),
            "n_ratings": explicit.groupby("work_key").size(),
            "avg_rating": explicit.groupby("work_key")["rating"].mean(),
        }
    ).fillna({"n_ratings": 0})

    catalog = (
        first[["title", "author", "publisher", "isbn", "image_url"]]
        .join(year)
        .join(n_editions.rename("n_editions"))
        .join(stats, how="inner")
        .sort_values(["n_interactions", "title"], ascending=[False, True])
        .reset_index()
    )
    catalog["n_ratings"] = catalog["n_ratings"].astype("int64")
    catalog.insert(0, "work_id", np.arange(len(catalog), dtype="int64"))
    return catalog


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def build_dataset(
    raw_dir: Path = config.RAW_DIR,
    out_dir: Path = config.PROCESSED_DIR,
    min_user: int = config.MIN_USER_INTERACTIONS,
    min_item: int = config.MIN_ITEM_INTERACTIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full cleaning pipeline and write two gzipped CSV files:

    * ``interactions.csv.gz``: ``user_id, work_id, rating`` (rating 0 = implicit)
    * ``books.csv.gz``: the work catalog

    Gzipped CSV is as compact as Parquet for this data and needs no optional
    dependency, so the project runs anywhere pandas does.
    """
    raw = load_raw(raw_dir)
    books = clean_books(raw["books"])
    ratings = clean_ratings(raw["ratings"], books)
    filtered = kcore_filter(ratings, min_user, min_item)
    catalog = build_catalog(books, filtered)

    interactions = (
        filtered.merge(catalog[["work_key", "work_id"]], on="work_key")[["user_id", "work_id", "rating"]]
        .sort_values(["user_id", "work_id"])
        .reset_index(drop=True)
    )
    interactions["user_id"] = interactions["user_id"].astype("int32")
    interactions["work_id"] = interactions["work_id"].astype("int32")
    catalog = catalog.drop(columns="work_key")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gzip = {"method": "gzip", "mtime": 0}  # fixed timestamp -> byte-identical rebuilds
    interactions.to_csv(out_dir / config.PROCESSED_FILES["interactions"], index=False, compression=gzip)
    catalog.to_csv(out_dir / config.PROCESSED_FILES["books"], index=False, compression=gzip)
    log.info(
        "Wrote %d interactions from %d users on %d books to %s",
        len(interactions),
        interactions["user_id"].nunique(),
        len(catalog),
        out_dir,
    )
    return interactions, catalog


def load_processed(processed_dir: Path = config.PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ``(interactions, books)`` written by :func:`build_dataset`."""
    processed_dir = Path(processed_dir)
    interactions = pd.read_csv(
        processed_dir / config.PROCESSED_FILES["interactions"],
        dtype={"user_id": "int32", "work_id": "int32", "rating": "int8"},
    )
    books = pd.read_csv(
        processed_dir / config.PROCESSED_FILES["books"],
        dtype={"isbn": str, "title": str, "author": str, "publisher": str, "image_url": str},
        keep_default_na=False,
        na_values={"year": [""], "avg_rating": [""]},
    )
    return interactions, books


def to_csr(interactions: pd.DataFrame, n_items: int) -> tuple[sp.csr_matrix, np.ndarray]:
    """Binary user x item matrix. Returns the matrix and the user ids of its rows."""
    user_ids, rows = np.unique(interactions["user_id"].to_numpy(), return_inverse=True)
    cols = interactions["work_id"].to_numpy()
    data = np.ones(len(rows), dtype=np.float32)
    X = sp.csr_matrix((data, (rows, cols)), shape=(len(user_ids), n_items))
    X.sum_duplicates()
    X.data[:] = 1.0
    return X, user_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the processed dataset from the raw CSVs.")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--min-user", type=int, default=config.MIN_USER_INTERACTIONS)
    parser.add_argument("--min-item", type=int, default=config.MIN_ITEM_INTERACTIONS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_dataset(args.raw_dir, args.out_dir, args.min_user, args.min_item)


if __name__ == "__main__":
    main()
