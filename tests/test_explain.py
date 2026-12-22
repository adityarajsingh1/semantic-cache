import pytest

from semantic_cache import CachedLLM, Completion, ExactCache, Request, SemanticCache
from semantic_cache.providers.fake import FakeLLM


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def setup():
    clock = Clock()
    cache = SemanticCache(threshold=0.8, ttl_seconds=600, clock=clock)
    llm = CachedLLM(FakeLLM(), cache)
    for q in ["How do I cancel my order?", "What are your opening hours?"]:
        llm.ask(q)
    clock.now += 120
    return llm, cache, clock


def test_exact_hit(setup):
    llm, _, _ = setup
    e = llm.explain(Request.ask("how do I cancel my order"))
    assert e.decision == "exact hit" and e.hit
    assert e.candidates[0].similarity == 1.0
    assert e.candidates[0].age_seconds == 120


def test_similar_hit(setup):
    llm, _, _ = setup
    e = llm.explain(Request.ask("how do I cancel my ordr"))
    assert e.decision == "similar hit"
    assert "'How do I cancel my order?' scores 0." in e.reason
    assert e.candidates[0].question == "How do I cancel my order?"


def test_a_miss_says_how_close_it_came(setup):
    llm, _, _ = setup
    e = llm.explain(Request.ask("How do I cancel my subscription?"))
    assert e.decision == "miss" and not e.hit
    assert e.reason.startswith("the closest cached question scores 0.7")
    assert e.reason.endswith("below the threshold 0.8")
    # candidates are listed most similar first, and at most k of them
    scores = [c.similarity for c in e.candidates]
    assert scores == sorted(scores, reverse=True) and len(scores) == 2
    assert len(llm.explain(Request.ask("cancel subscription"), k=1).candidates) == 1


def test_expired_answers_are_shown_but_not_used(setup):
    llm, _, clock = setup
    clock.now += 600
    e = llm.explain(Request.ask("how do I cancel my order"))
    assert e.decision == "miss"
    assert e.reason == "every similar cached answer has expired"
    assert e.candidates[0].expired
    assert "(expired)" in str(e)


def test_nothing_cached_in_this_context(setup):
    llm, _, _ = setup
    e = llm.explain(Request.ask("How do I cancel my order?", system="another app"))
    assert (e.decision, e.reason) == ("miss", "nothing is cached in this context yet")


def test_explain_changes_nothing(setup):
    llm, cache, clock = setup
    clock.now += 600  # everything has expired
    llm.explain(Request.ask("How do I cancel my order?"))
    assert len(cache) == 2  # a lookup would have dropped both
    assert llm.stats.requests == 2


def test_explain_agrees_with_what_happens(setup):
    llm, _, _ = setup
    for q in ["how do I cancel my ordr", "How do I cancel my subscription?", "opening hours?", "hi"]:
        expected = llm.explain(Request.ask(q)).hit
        assert llm.ask(q).hit == expected, q


def test_requests_that_arent_cached():
    llm = CachedLLM(FakeLLM())
    e = llm.explain(Request.ask("Write a poem", temperature=0.9))
    assert e.decision == "not cached"
    assert "temperature 0.9 is above max_temperature 0" in e.reason
    assert llm.explain(Request.ask("  ")).decision == "not cached"


def test_the_exact_cache_explains_too():
    cache = ExactCache()
    cache.put(Request.ask("What is RAG?"), Completion("retrieval", "m"))
    assert cache.explain(Request.ask("what is rag")).decision == "exact hit"
    e = cache.explain(Request.ask("what's RAG"))
    assert (e.decision, e.reason) == ("miss", "no cached question matches it exactly")


def test_str(setup):
    llm, _, _ = setup
    text = str(llm.explain(Request.ask("How do I cancel my subscription?")))
    first, *rest = text.splitlines()
    assert first.startswith("miss: the closest cached question scores")
    assert rest[0].strip().startswith("0.") and "'How do I cancel my order?', cached 120s ago" in rest[0]
