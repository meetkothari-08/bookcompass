"""Recommendation models. All share the interface in :mod:`bookcompass.models.base`."""

from bookcompass.models.base import Recommender
from bookcompass.models.itemknn import ItemKNN
from bookcompass.models.popularity import Popularity
from bookcompass.models.svd import SVD
from bookcompass.models.userknn import UserKNN

MODELS: dict[str, type[Recommender]] = {
    "Popularity": Popularity,
    "ItemKNN": ItemKNN,
    "UserKNN": UserKNN,
    "SVD": SVD,
}

__all__ = ["MODELS", "SVD", "ItemKNN", "Popularity", "Recommender", "UserKNN"]
