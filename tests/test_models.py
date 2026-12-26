import numpy as np
import pytest

from bookcompass.models import MODELS, ItemKNN, UserKNN
from bookcompass.models.base import single_row

SMALL_PARAMS = {
    "Popularity": {},
    "ItemKNN": {"k": 10, "shrink": 1, "block_size": 7},
    "UserKNN": {"k": 10, "shrink": 1},
    "SVD": {"n_factors": 4},
}


@pytest.fixture(params=list(MODELS))
def fitted(request, block_matrix):
    name = request.param
    return name, MODELS[name](**SMALL_PARAMS[name]).fit(block_matrix)


def test_recommend_shape_and_excludes_seen(fitted, block_matrix):
    _, model = fitted
    recs = model.recommend(block_matrix, k=5)
    assert recs.shape == (60, 5)
    for u in range(60):
        seen = set(block_matrix[u].indices)
        assert not seen & set(recs[u])
        assert len(set(recs[u])) == 5


def test_personalised_models_stay_in_cluster(fitted, block_matrix):
    name, model = fitted
    if name == "Popularity":
        pytest.skip("not personalised")
    recs = model.recommend(block_matrix, k=3)
    in_cluster = np.where(np.arange(60)[:, None] < 30, recs < 15, recs >= 15)
    assert in_cluster.mean() > 0.9


def test_fold_in_new_user(fitted):
    name, model = fitted
    row = single_row([16, 17, 18], 30)
    recs = model.recommend(row, k=3)[0]
    assert not {16, 17, 18} & set(recs)
    if name != "Popularity":
        assert (recs >= 15).all()


def test_similar_items_in_cluster(fitted):
    name, model = fitted
    if name == "Popularity":
        with pytest.raises(NotImplementedError):
            model.similar_items(0)
        return
    items, sims = model.similar_items(3, k=5)
    assert 3 not in items
    assert (items < 15).all()
    assert (np.diff(sims) <= 1e-6).all()


def test_itemknn_similarity_matches_formula(block_matrix):
    model = ItemKNN(k=29, shrink=0).fit(block_matrix)
    X = block_matrix.toarray()
    co = X[:, 0] @ X[:, 1]
    expected = co / (np.sqrt(X[:, 0].sum()) * np.sqrt(X[:, 1].sum()))
    assert model.W_[0, 1] == pytest.approx(expected, rel=1e-5)


def test_userknn_uses_cosine_between_users(block_matrix):
    """With k = all users and no shrinkage, a book's score is the sum of the
    cosine similarities of the users who read it."""
    model = UserKNN(k=60, shrink=0).fit(block_matrix)
    X = block_matrix.toarray()
    norms = np.sqrt(X.sum(axis=1))
    sims = (X @ X[0]) / (norms * norms[0])
    expected = sims @ X
    assert model.score(block_matrix[0])[0] == pytest.approx(expected, rel=1e-5)
