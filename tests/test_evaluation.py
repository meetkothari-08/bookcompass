import numpy as np
import pytest
import scipy.sparse as sp

from bookcompass.evaluation import beyond_accuracy, evaluate, ranking_metrics, train_test_split_per_user
from bookcompass.models import ItemKNN, Popularity
from bookcompass.models.base import top_k


def test_split_is_a_partition(block_matrix):
    train, test = train_test_split_per_user(block_matrix, 0.2, seed=3)
    assert (train.multiply(test)).nnz == 0
    assert (train + test - block_matrix).nnz == 0
    assert (np.diff(train.indptr) >= 1).all()
    assert (np.diff(test.indptr) >= 1).all()


def test_split_is_reproducible(block_matrix):
    a = train_test_split_per_user(block_matrix, seed=1)[1]
    b = train_test_split_per_user(block_matrix, seed=1)[1]
    assert (a != b).nnz == 0


def test_ranking_metrics_hand_computed():
    test = sp.csr_matrix(np.array([[1, 1, 0, 0, 0], [0, 0, 0, 0, 1]], dtype=np.float32))
    recs = np.array([[0, 2, 3], [2, 3, 1]])
    m = ranking_metrics(recs, test)
    # user 0: one hit at rank 1 out of 2 relevant
    assert m.loc[0, "precision@3"] == pytest.approx(1 / 3)
    assert m.loc[0, "recall@3"] == pytest.approx(1 / 2)
    assert m.loc[0, "ndcg@3"] == pytest.approx(1 / (1 + 1 / np.log2(3)))
    assert m.loc[0, "hit_rate@3"] == 1
    # user 1: no hits
    assert m.loc[1, ["precision@3", "recall@3", "ndcg@3", "hit_rate@3"]].sum() == 0


def test_top_k_sorted():
    scores = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert top_k(scores, 3).tolist() == [[1, 3, 2]]


def test_beyond_accuracy():
    out = beyond_accuracy(np.array([[0, 1], [0, 1]]), np.array([10, 5, 1, 1]), n_users=10)
    assert out["coverage"] == 0.5
    assert out["novelty"] == pytest.approx((0 + 1) / 2)


def test_personalised_model_beats_popularity(block_matrix):
    train, test = train_test_split_per_user(block_matrix, 0.3, seed=0)
    knn, _ = evaluate(ItemKNN(k=10).fit(train), train, test, k=5)
    pop, _ = evaluate(Popularity().fit(train), train, test, k=5)
    assert knn["recall@5"] > pop["recall@5"]
