import json

import pytest

from semantic_cache import ExactCache, SemanticCache
from semantic_cache.dataset import Pair, load_pairs
from semantic_cache.replay import (
    Assumptions,
    LoggedRequest,
    compare,
    intents,
    load_log,
    replay,
    simulate_traffic,
)


def pair(i, a, b, same):
    return Pair(f"t-{i:03d}", a, b, same, "paraphrase" if same else "near-miss", "t")


PAIRS = [
    pair(1, "How do I exit vim?", "how to quit vim", True),
    pair(2, "how to quit vim", "close vim editor", True),
    pair(3, "How do I exit vim?", "How do I exit vim without saving?", False),
]


def test_intents_join_same_answer_pairs_transitively():
    groups = intents(PAIRS)
    assert sorted(map(sorted, groups.values())) == [
        ["How do I exit vim without saving?"],
        ["How do I exit vim?", "close vim editor", "how to quit vim"],
    ]


def test_simulated_traffic_is_reproducible_and_skewed():
    pairs = load_pairs()
    log = simulate_traffic(pairs, requests=1000, seed=3)
    assert log == simulate_traffic(pairs, requests=1000, seed=3)
    assert log != simulate_traffic(pairs, requests=1000, seed=4)
    counts: dict[str, int] = {}
    for r in log:
        counts[r.intent] = counts.get(r.intent, 0) + 1
    top = sorted(counts.values(), reverse=True)
    assert top[0] > 10 * top[len(top) // 2]  # a few intents get most of the traffic
    with pytest.raises(ValueError):
        simulate_traffic(pairs, requests=0)


LOG = [
    LoggedRequest("How do I exit vim?", "vim"),
    LoggedRequest("how do i exit vim", "vim"),  # exact repeat
    LoggedRequest("How do I exit vim without saving?", "vim-nosave"),  # a near-miss
    LoggedRequest("How do I exit vim?", "vim"),
]
CHEAP = Assumptions(input_price=1.0, output_price=2.0, answer_tokens=100, provider_ms=500)


def test_no_cache():
    r = replay(LOG, None, "none", CHEAP)
    assert (r.provider_calls, r.hits, r.wrong_hits, r.saving) == (4, 0, 0, 0.0)
    assert r.cost == pytest.approx(r.cost_without_cache)
    assert r.latencies_ms == [500.0] * 4


def test_exact_cache():
    r = replay(LOG, ExactCache(), "exact", CHEAP)
    assert (r.provider_calls, r.hits, r.wrong_hits) == (2, 2, 0)
    assert r.hit_rate == 0.5 and r.wrong_rate == 0.0
    assert r.cost == pytest.approx(CHEAP.call_cost(LOG[0].question) + CHEAP.call_cost(LOG[2].question))
    assert 0 < r.saving < 1
    # hits are fast, misses pay the assumed provider time
    assert sum(x < 50 for x in r.latencies_ms) == 2
    assert r.latency(100) >= 500


def test_a_loose_semantic_cache_serves_wrong_answers_and_they_are_counted():
    r = replay(LOG, SemanticCache(threshold=0.5), "loose", CHEAP)
    assert r.hits == 3 and r.wrong_hits == 1  # the near-miss got vim's answer
    assert r.wrong_rate == 0.25


def test_without_intents_wrong_hits_are_unknown():
    log = [LoggedRequest(r.question) for r in LOG]
    r = replay(log, ExactCache(), "exact", CHEAP)
    assert r.wrong_hits is None and r.wrong_rate is None and r.hits == 2


def test_compare_starts_each_cache_empty():
    reports = compare(LOG, {"none": lambda: None, "exact": ExactCache, "exact again": ExactCache}, CHEAP)
    assert [r.name for r in reports] == ["none", "exact", "exact again"]
    assert reports[1].hits == reports[2].hits == 2


def test_call_cost():
    a = Assumptions(input_price=1.0, output_price=4.0, answer_tokens=300)
    assert a.call_cost("x" * 40) == pytest.approx((10 * 1.0 + 300 * 4.0) / 1e6)


def test_load_log(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text(
        json.dumps({"question": "hi", "intent": "greet"}) + "\n\n" + json.dumps({"question": "yo"})
    )
    assert load_log(path) == [LoggedRequest("hi", "greet"), LoggedRequest("yo")]
    path.write_text('{"question": "ok"}\n{"q": "missing"}\n')
    with pytest.raises(ValueError, match="log.jsonl:2"):
        load_log(path)
    path.write_text('{"question": "  "}\n')
    with pytest.raises(ValueError, match="non-empty"):
        load_log(path)
