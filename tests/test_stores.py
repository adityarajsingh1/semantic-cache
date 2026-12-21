import numpy as np
import pytest

from semantic_cache.embedders import HashingEmbedder
from semantic_cache.stores import InMemoryStore


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_search_returns_the_nearest_first():
    store = InMemoryStore(dim=2)
    store.add("east", unit(1, 0), "E")
    store.add("north", unit(0, 1), "N")
    store.add("north-east", unit(1, 1), "NE")
    matches = store.search(unit(1, 0.1), k=2)
    assert [m.id for m in matches] == ["east", "north-east"]
    assert matches[0].payload == "E"
    assert matches[0].score == pytest.approx(float(unit(1, 0.1) @ unit(1, 0)))
    assert len(store.search(unit(1, 0), k=10)) == 3
    assert store.search(unit(1, 0), k=0) == []


def test_namespaces_are_separate():
    store = InMemoryStore(dim=2)
    store.add("a", unit(1, 0), namespace="shop-a")
    store.add("b", unit(1, 0), namespace="shop-b")
    assert [m.id for m in store.search(unit(1, 0), k=5, namespace="shop-a")] == ["a"]
    assert store.search(unit(1, 0), namespace="") == []
    assert len(store) == 2


def test_adding_the_same_id_replaces_it():
    store = InMemoryStore(dim=2)
    store.add("x", unit(1, 0), "old")
    store.add("x", unit(0, 1), "new")
    [m] = store.search(unit(0, 1), k=5)
    assert (m.id, m.payload, round(m.score, 6)) == ("x", "new", 1.0)
    assert len(store) == 1


def test_remove():
    store = InMemoryStore(dim=2)
    for i, v in enumerate([unit(1, 0), unit(0, 1), unit(1, 1)]):
        store.add(f"v{i}", v, i)
    assert store.remove("v0")
    assert not store.remove("v0")
    assert not store.remove("v1", namespace="other")
    # the rows after the removed one still line up with their ids and payloads
    [m] = store.search(unit(1, 1))
    assert (m.id, m.payload) == ("v2", 2)
    assert store.remove("v1") and store.remove("v2")
    assert len(store) == 0 and store.search(unit(1, 0)) == []


def test_vectors_must_have_the_right_length():
    store = InMemoryStore(dim=3)
    with pytest.raises(ValueError, match="length 3"):
        store.add("x", unit(1, 0))
    with pytest.raises(ValueError):
        InMemoryStore(dim=0)


def test_with_the_hashing_embedder():
    emb = HashingEmbedder(dim=1024)
    questions = ["How do I reset my password?", "What are your opening hours?", "Where is my order?"]
    store = InMemoryStore(emb.dim)
    for q, v in zip(questions, emb.embed(questions), strict=True):
        store.add(q, v, payload=f"answer to {q}")
    [best] = store.search(emb.embed(["when are you open"])[0])
    assert best.id == "What are your opening hours?"
