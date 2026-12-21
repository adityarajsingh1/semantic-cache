import subprocess
import sys

import numpy as np
import pytest

from semantic_cache.embedders import (
    Embedder,
    HashingEmbedder,
    available_embedders,
    get_embedder,
    normalize_rows,
    register_embedder,
    similarity,
)


@pytest.fixture(scope="module")
def emb():
    return HashingEmbedder()


def test_rows_are_unit_length_and_empty_text_is_zero(emb):
    v = emb.embed(["How do I reset my password?", "", "???"])
    assert v.shape == (3, emb.dim) and v.dtype == np.float32
    assert np.linalg.norm(v[0]) == pytest.approx(1.0, abs=1e-6)
    assert not v[1].any() and not v[2].any()
    assert emb.embed([]).shape == (0, emb.dim)


def test_case_and_punctuation_dont_matter(emb):
    assert similarity(emb, "What is RAG?", "what is rag") == pytest.approx(1.0, abs=1e-6)


def test_rewordings_score_above_unrelated_questions(emb):
    q = "How do I reset my password?"
    reworded = similarity(emb, q, "password reset steps")
    typo = similarity(emb, q, "how do i reset my pasword")
    unrelated = similarity(emb, q, "What's the weather in Berlin?")
    assert typo > reworded > unrelated
    assert typo > 0.7


def test_word_order_counts_a_little(emb):
    assert similarity(emb, "dog bites man", "man bites dog") < 1.0 - 1e-3


def test_the_same_text_gives_the_same_vector_in_another_process(emb):
    # a persisted cache only works if vectors don't depend on the process's hash seed
    code = (
        "from semantic_cache.embedders import HashingEmbedder;"
        "v = HashingEmbedder().embed(['reset my password'])[0];"
        "print(','.join(f'{x:.6f}' for x in v[v != 0][:8]))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env={"PYTHONHASHSEED": "1"}
    ).stdout.strip()
    v = emb.embed(["reset my password"])[0]
    assert out == ",".join(f"{x:.6f}" for x in v[v != 0][:8])


def test_settings_are_checked():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=8)
    with pytest.raises(ValueError):
        HashingEmbedder(char_ngrams=(4, 2))


def test_normalize_rows():
    rows = normalize_rows(np.array([[3, 4], [0, 0]], dtype=np.float32))
    np.testing.assert_allclose(rows, [[0.6, 0.8], [0.0, 0.0]], rtol=1e-6)


def test_registry():
    assert "hashing" in available_embedders()
    e = get_embedder("hashing", dim=64)
    assert isinstance(e, Embedder) and e.dim == 64
    with pytest.raises(ValueError, match="no embedder called 'nope'"):
        get_embedder("nope")
    with pytest.raises(ValueError, match="already registered"):
        register_embedder("hashing")(type("Other", (), {}))
