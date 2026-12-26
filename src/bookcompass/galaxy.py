"""Book Galaxy: a 2-D map of the catalogue learned from reading behaviour.

Each book is represented by its SVD vector: books read by the same people end
up close together, without the model ever seeing a genre label. The first SVD
factor is dropped because it mostly measures popularity (correlation 0.94 with
the number of readers), and we want groups based on taste, not popularity.
The embeddings are projected to 2-D with t-SNE and grouped with k-means;
each cluster is named after its most-read authors.

Run ``python -m bookcompass.galaxy`` to (re)build ``data/processed/book_map.csv.gz``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

from bookcompass import config
from bookcompass.data import load_processed, to_csr
from bookcompass.models import SVD

log = logging.getLogger(__name__)
MAP_FILE = "book_map.csv.gz"


def book_vectors(X, n_factors: int = 64, seed: int = config.RANDOM_SEED) -> np.ndarray:
    """SVD book vectors without the first (popularity) factor, scaled to unit length."""
    svd = SVD(n_factors=n_factors, random_state=seed).fit(X)
    vectors = (svd.V_ * svd.singular_values_)[:, 1:]
    return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)


def build_map(
    n_clusters: int = 16, seed: int = config.RANDOM_SEED, out_path: Path = config.PROCESSED_DIR / MAP_FILE
) -> pd.DataFrame:
    interactions, books = load_processed()
    X, _ = to_csr(interactions, len(books))
    log.info("Computing SVD book vectors")
    emb = book_vectors(X, seed=seed)

    log.info("Clustering %d books into %d neighbourhoods", len(emb), n_clusters)
    clusters = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(emb)

    log.info("Projecting to 2-D with t-SNE (about a minute)")
    xy = TSNE(n_components=2, perplexity=40, init="pca", metric="cosine", random_state=seed).fit_transform(
        emb
    )

    books = books.sort_values("work_id").reset_index(drop=True)
    galaxy = pd.DataFrame(
        {"work_id": books["work_id"], "x": xy[:, 0].round(3), "y": xy[:, 1].round(3), "cluster": clusters}
    )
    galaxy["cluster_name"] = galaxy["cluster"].map(name_clusters(books, clusters))
    galaxy.to_csv(out_path, index=False, compression={"method": "gzip", "mtime": 0})
    log.info("Wrote %s", out_path)
    return galaxy


def name_clusters(books: pd.DataFrame, clusters: np.ndarray, n_authors: int = 3) -> dict[int, str]:
    """Name each cluster after its most-read authors, e.g. ``"Rowling · Tolkien · Pullman"``."""
    df = books.assign(cluster=clusters)
    names = {}
    for c, group in df.groupby("cluster"):
        top = (
            group.groupby("author")["n_interactions"].sum().sort_values(ascending=False).head(n_authors).index
        )
        names[int(c)] = " · ".join(a.split()[-1] if a.split() else a for a in top)
    return names


# Genre label for each group of the committed map. The groups were found without
# any genre data; these labels were written afterwards by reading each group's
# most-read titles. A few groups are genuinely mixed and are labelled that way.
# If the map is rebuilt with different groups, unknown names fall back to the
# author names.
GENRE_LABELS: dict[str, str] = {
    "King · Grisham · Patterson": "Blockbuster Bestsellers",
    "Christie · Shakespeare · Brown": "Non-fiction & Humour",
    "Kingsolver · Shreve · Atwood": "Book-Club Fiction",
    "Roberts · Coulter · Lindsey": "Romance",
    "Johansen · Patterson · Macomber": "Popular Suspense",
    "Perry · George · Connelly": "Crime & Forensic Mysteries",
    "Clancy · Ludlum · Cussler": "Spy & Techno-Thrillers",
    "David · King · Cornwell": "Mixed: Mysteries & Genre Fiction",
    "Stine · Cleary · Martin": "Children's & Young Adult",
    "McCaffrey · Anthony · Tolkien": "Fantasy & Sci-Fi",
    "Shapero · Austen · Brown": "Classics",
    "Binchy · Kinsella · McLaughlin": "Chick-lit & Feel-good Fiction",
    "Deveraux · Bach · Putney": "Inspirational & Women's Fiction",
    "Saul · Andrews · Plain": "Mixed: Thrillers & Self-help",
    "Braun · Francis · Parker": "Crime Thrillers",
    "Paretsky · Hoffman · Francis": "Mixed: Eclectic Fiction",
}


def load_map(path: Path = config.PROCESSED_DIR / MAP_FILE) -> pd.DataFrame | None:
    """Load the map and add a ``genre`` column (see :data:`GENRE_LABELS`)."""
    if not Path(path).exists():
        return None
    galaxy = pd.read_csv(path)
    galaxy["genre"] = galaxy["cluster_name"].map(GENRE_LABELS).fillna(galaxy["cluster_name"])
    return galaxy


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--clusters", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    build_map(args.clusters)


if __name__ == "__main__":
    main()
