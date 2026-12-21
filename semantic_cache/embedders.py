"""
Turning questions into vectors, so that questions with similar meanings end up close together.

An embedder has a `name`, a `dim` and an `embed(texts)` method returning one L2-normalised row per
text, so the dot product of two rows is their cosine similarity::

    @register_embedder("my-embedder")
    class MyEmbedder:
        name = "my-embedder"
        dim = 384

        def embed(self, texts: Sequence[str]) -> Vectors: ...

The default, `HashingEmbedder`, needs no model download, no training and no network. It compares
words, word pairs and pieces of words, so it catches rewordings that share vocabulary ("reset my
password" / "password reset") and typos, but not synonyms with nothing in common ("cancel" /
"terminate"). A real embedding model plugs in through the same interface.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from importlib.metadata import entry_points
from typing import Any, Protocol, TypeVar, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from semantic_cache.cache import normalize

Vectors = NDArray[np.float32]
ENTRY_POINT_GROUP = "semantic_cache.embedders"
_WORD = re.compile(r"\w+")


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> Vectors: ...


def normalize_rows(vectors: Vectors) -> Vectors:
    """Scale each row to length 1; all-zero rows (an empty text) stay zero."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    out: Vectors = np.zeros_like(vectors)
    np.divide(vectors, norms, out=out, where=norms > 0)
    return out


EmbedderFactory = Callable[..., Embedder]
F = TypeVar("F", bound=EmbedderFactory)
_REGISTRY: dict[str, EmbedderFactory] = {}


def register_embedder(name: str) -> Callable[[F], F]:
    def deco(factory: F) -> F:
        if name in _REGISTRY and _REGISTRY[name] is not factory:
            raise ValueError(f"an embedder called {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def available_embedders() -> list[str]:
    return sorted(set(_REGISTRY) | {ep.name for ep in entry_points(group=ENTRY_POINT_GROUP)})


def get_embedder(name: str = "hashing", **settings: Any) -> Embedder:
    if name not in _REGISTRY:
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            if ep.name == name:
                _REGISTRY[name] = ep.load()
                break
        else:
            raise ValueError(f"no embedder called {name!r}; available: {', '.join(available_embedders())}")
    return _REGISTRY[name](**settings)


def _bucket(feature: str, dim: int) -> tuple[int, float]:
    """Where a feature lands and with which sign. Python's hash() changes between runs, so this
    uses blake2b: the same text must map to the same vector in every process, or a persisted
    cache would never hit."""
    h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
    return h % dim, (1.0 if (h >> 63) & 1 else -1.0)


@register_embedder("hashing")
class HashingEmbedder:
    """Words, word pairs and character n-grams, hashed into a fixed-size vector.

    The three kinds of feature are weighted separately: whole words carry most of the meaning,
    word pairs keep some word order ("dog bites man" / "man bites dog"), and character n-grams
    make typos and word forms ("reset" / "resetting") count as close.
    """

    name = "hashing"

    def __init__(
        self,
        dim: int = 4096,
        char_ngrams: tuple[int, int] = (3, 5),
        weights: tuple[float, float, float] = (1.0, 0.5, 0.5),
    ) -> None:
        if dim < 16:
            raise ValueError("dim must be at least 16")
        lo, hi = char_ngrams
        if not 1 <= lo <= hi:
            raise ValueError("char_ngrams must be (low, high) with 1 <= low <= high")
        self.dim = dim
        self.char_ngrams = char_ngrams
        self.weights = weights

    def features(self, text: str) -> list[Counter[str]]:
        words = _WORD.findall(normalize(text))
        pairs = [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]
        lo, hi = self.char_ngrams
        grams: list[str] = []
        for w in words:
            padded = f"<{w}>"
            for n in range(lo, hi + 1):
                grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
        return [Counter(words), Counter(pairs), Counter(grams)]

    def _one(self, text: str) -> Vectors:
        vector = np.zeros(self.dim, dtype=np.float32)
        for prefix, counts, weight in zip(("w:", "p:", "c:"), self.features(text), self.weights, strict=True):
            if not counts:
                continue
            part = np.zeros(self.dim, dtype=np.float32)
            for feature, count in counts.items():
                index, sign = _bucket(prefix + feature, self.dim)
                # repeating a word shouldn't swamp the rest
                part[index] += sign * (1.0 + math.log(count))
            # each kind of feature contributes by its weight, however many features it has
            vector += weight * part / max(float(np.linalg.norm(part)), 1e-12)
        return vector

    def embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize_rows(np.stack([self._one(t) for t in texts]))


def similarity(embedder: Embedder, a: str, b: str) -> float:
    """Cosine similarity of two texts, for exploring and for `explain`."""
    va, vb = embedder.embed([a, b])
    return float(va @ vb)
