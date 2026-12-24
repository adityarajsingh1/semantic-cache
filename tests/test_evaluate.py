import numpy as np
import pytest

from semantic_cache.dataset import Pair, load_pairs
from semantic_cache.embedders import HashingEmbedder
from semantic_cache.evaluate import Scored, at_threshold, exact_baseline, score_pairs


def pair(i, same, kind, a="q", b=None):
    return Pair(f"test-{i:03d}", a, b or f"other {i}", same, kind, "test")


SCORED = [
    Scored(pair(1, True, "paraphrase"), 0.9),
    Scored(pair(2, True, "paraphrase"), 0.6),
    Scored(pair(3, True, "typo"), 0.95),
    Scored(pair(4, False, "near-miss"), 0.92),
    Scored(pair(5, False, "near-miss"), 0.5),
    Scored(pair(6, False, "unrelated"), 0.1),
]


def test_at_threshold():
    r = at_threshold(SCORED, 0.8)
    assert (r.same_pairs, r.different_pairs, r.hits, r.false_hits) == (3, 3, 2, 1)
    assert r.hit_rate == pytest.approx(2 / 3)
    assert r.false_hit_rate == pytest.approx(1 / 3)
    assert r.precision == pytest.approx(2 / 3)
    assert r.by_kind["paraphrase"].served == 1 and r.by_kind["paraphrase"].pairs == 2
    assert r.by_kind["near-miss"].served_rate == 0.5
    assert "related" not in r.by_kind


def test_the_threshold_itself_counts_as_served():
    assert at_threshold(SCORED, 0.9).hits == 2


def test_nothing_served():
    r = at_threshold(SCORED, 0.99)
    assert (r.hits, r.false_hits, r.precision) == (0, 0, None)


def test_score_pairs_matches_the_embedder():
    e = HashingEmbedder(dim=256)
    pairs = [pair(1, True, "typo", "reset my password", "reset my pasword")]
    [s] = score_pairs(pairs, e)
    va, vb = e.embed(["reset my password", "reset my pasword"])
    assert s.similarity == pytest.approx(float(va @ vb))
    assert score_pairs([], e) == []


def test_exact_baseline_never_serves_a_wrong_answer_on_the_dataset():
    r = exact_baseline(load_pairs())
    # the dataset leaves out pairs that are identical once normalized, so exact matching serves none
    assert (r.hits, r.false_hits, r.precision) == (0, 0, None)


def test_on_the_shipped_pairs():
    scored = score_pairs(load_pairs(), HashingEmbedder())
    sims = np.array([s.similarity for s in scored])
    assert ((sims >= -1.0) & (sims <= 1.0 + 1e-6)).all()
    r = at_threshold(scored, 0.85)
    assert r.same_pairs + r.different_pairs == len(scored)
