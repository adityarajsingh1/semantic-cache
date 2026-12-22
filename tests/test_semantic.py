import pytest

from semantic_cache import CachedLLM
from semantic_cache.providers.fake import FakeLLM
from semantic_cache.semantic import SemanticCache


def llm(threshold=0.8):
    fake = FakeLLM()
    return fake, CachedLLM(fake, SemanticCache(threshold=threshold))


def test_a_close_rewording_is_a_hit():
    fake, cached = llm()
    first = cached.ask("How do I reset my password?")
    second = cached.ask("how do i reset my pasword")  # a typo
    assert not first.hit and second.hit
    assert second.completion == first.completion
    assert second.matched == "How do I reset my password?"
    assert 0.8 <= second.similarity < 1.0
    assert len(fake.calls) == 1


def test_exact_matches_come_first_and_score_one():
    _, cached = llm()
    cached.ask("What is RAG?")
    answer = cached.ask("what is rag")
    assert answer.hit and answer.similarity == 1.0


def test_below_the_threshold_is_a_miss():
    fake, cached = llm(threshold=0.8)
    cached.ask("How do I cancel my order?")
    # about 0.78 with the hashing embedder: close, and a different question
    assert not cached.ask("How do I cancel my subscription?").hit
    assert len(fake.calls) == 2


def test_the_threshold_decides():
    _, loose = llm(threshold=0.7)
    loose.ask("How do I cancel my order?")
    assert loose.ask("How do I cancel my subscription?").hit  # the wrong answer, served


def test_the_nearest_question_wins():
    _, cached = llm(threshold=0.5)
    for q in ["How do I reset my password?", "How do I change my email address?"]:
        cached.ask(q)
    assert cached.ask("how can I reset the password").matched == "How do I reset my password?"


def test_only_answers_from_the_same_context_are_used():
    _, cached = llm()
    cached.ask("Summarise our refund policy", system="You work for shop A")
    assert not cached.ask("Summarise our refund policy please", system="You work for shop B").hit
    assert cached.ask("summarise our refund policy", system="You work for shop A").hit


def test_threshold_must_be_a_cosine():
    with pytest.raises(ValueError):
        SemanticCache(threshold=1.5)


def test_len_counts_cached_questions():
    _, cached = llm()
    cached.ask("one question")
    cached.ask("another question entirely")
    cached.ask("one question")
    assert len(cached.cache) == 2
