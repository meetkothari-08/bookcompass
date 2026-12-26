import numpy as np
import pytest

from bookcompass.evaluation import evaluate, train_test_split_per_user
from bookcompass.models import ItemKNN
from bookcompass.rerank import NoveltyReranked, log_popularity, novelty_rerank


def test_zero_adventurousness_is_identity():
    scores = np.random.default_rng(0).random((3, 20)).astype(np.float32)
    assert novelty_rerank(scores, np.zeros(20, dtype=np.float32), 0.0) is scores


def test_high_adventurousness_prefers_unpopular_relevant_items():
    #            item:  0    1    2    3
    scores = np.array([[1.0, 0.9, 0.8, 0.0]], dtype=np.float32)
    popularity = np.array([1.0, 0.5, 0.0, 0.0], dtype=np.float32)
    out = novelty_rerank(scores, popularity, adventurousness=0.9, pool=4)
    assert np.argmax(out[0]) == 2  # relevant and least popular
    assert out[0, 3] == -np.inf  # zero-evidence item is never promoted


def test_excluded_items_stay_excluded():
    scores = np.array([[-np.inf, 0.5, 0.4]], dtype=np.float32)
    out = novelty_rerank(scores, np.zeros(3, dtype=np.float32), 0.5, pool=3)
    assert out[0, 0] == -np.inf


def test_log_popularity_range(block_matrix):
    p = log_popularity(block_matrix)
    assert p.min() >= 0 and p.max() == pytest.approx(1.0)


def test_reranked_model_raises_novelty(block_matrix):
    train, test = train_test_split_per_user(block_matrix, 0.3, seed=0)
    plain, _ = evaluate(NoveltyReranked(ItemKNN(k=10), 0.0).fit(train), train, test, k=3)
    bold, _ = evaluate(NoveltyReranked(ItemKNN(k=10), 0.9).fit(train), train, test, k=3)
    assert bold["novelty"] >= plain["novelty"]
