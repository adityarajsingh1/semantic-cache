import pytest

from semantic_cache import CachedLLM, ExactCache, Message, Request, normalize
from semantic_cache.providers.fake import FakeLLM


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("What is RAG?", "what is rag"),
        ("  How do I   reset my password ? ", "how do i reset my password"),
        ("Ｆｕｌｌ width", "full width"),
        ("Straße!!", "strasse"),
    ],
)
def test_normalize(a, b):
    assert normalize(a) == normalize(b)


def test_normalize_keeps_what_changes_the_meaning():
    assert normalize("Is 3.14 pi?") != normalize("Is 314 pi?")
    assert normalize("C++ or C?") != normalize("C or C++?")


def test_a_repeated_question_is_answered_from_the_cache():
    fake = FakeLLM()
    llm = CachedLLM(fake)
    first = llm.ask("What is RAG?")
    second = llm.ask("what is rag")
    assert (first.hit, second.hit) == (False, True)
    assert second.completion == first.completion
    assert second.matched == "What is RAG?"
    assert len(fake.calls) == 1
    s = llm.stats
    assert (s.requests, s.hits, s.misses, s.hit_rate) == (2, 1, 1, 0.5)
    assert s.tokens_saved == first.completion.input_tokens + first.completion.output_tokens
    assert s.provider_ms_saved == 800.0


def test_different_questions_miss():
    fake = FakeLLM()
    llm = CachedLLM(fake)
    llm.ask("What is RAG?")
    assert not llm.ask("What is a vector database?").hit
    assert len(fake.calls) == 2


def test_the_context_has_to_match():
    llm = CachedLLM(FakeLLM())
    llm.ask("Summarise our refund policy", system="You work for shop A")
    assert not llm.ask("Summarise our refund policy", system="You work for shop B").hit
    assert not llm.ask("Summarise our refund policy", system="You work for shop A", model="other").hit
    assert llm.ask("summarise our refund policy", system="You work for shop A").hit


def test_earlier_turns_are_part_of_the_context():
    llm = CachedLLM(FakeLLM())

    def chat(*turns):
        roles = ["user", "assistant"] * len(turns)
        return Request(tuple(Message(r, t) for r, t in zip(roles, turns, strict=False)))

    llm.complete(chat("I use Postgres", "ok", "How do I add an index?"))
    assert not llm.complete(chat("I use MongoDB", "ok", "How do I add an index?")).hit
    assert llm.complete(chat("I use Postgres", "ok", "how do I add an index")).hit


def test_requests_meant_to_vary_are_not_cached():
    fake = FakeLLM()
    llm = CachedLLM(fake)
    request = Request.ask("Write a poem about the sea", temperature=0.9)
    assert not llm.complete(request).hit
    assert not llm.complete(request).hit
    assert len(fake.calls) == 2
    assert llm.stats.requests == 2 and llm.stats.hits == 0

    relaxed = CachedLLM(FakeLLM(), max_temperature=1.0)
    relaxed.complete(request)
    assert relaxed.complete(request).hit


def test_least_recently_used_answers_are_dropped_first():
    cache = ExactCache(max_entries=2)
    llm = CachedLLM(FakeLLM(), cache)
    llm.ask("one")
    llm.ask("two")
    llm.ask("one")  # one is now the most recently used
    llm.ask("three")
    assert len(cache) == 2
    assert llm.ask("one").hit
    assert not llm.ask("two").hit


def test_max_entries_must_be_positive():
    with pytest.raises(ValueError):
        ExactCache(max_entries=0)
