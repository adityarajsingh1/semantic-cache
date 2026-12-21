"""
Where the cached questions' vectors live, and nearest-neighbour search over them.

A store keeps vectors in namespaces. The cache uses one namespace per request context (model,
settings, system prompt, earlier turns), so a search never returns an answer given in a different
context. A store implements `add`, `remove`, `search` and `__len__`; `InMemoryStore` is the default.
A persistent store and approximate search for big caches can plug in through the same interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from semantic_cache.embedders import Vectors


@dataclass(frozen=True)
class Match:
    id: str
    # cosine similarity, from -1 to 1; for normalised vectors, the dot product
    score: float
    payload: Any = None


class VectorStore(Protocol):
    def add(self, id: str, vector: Vectors, payload: Any = None, namespace: str = "") -> None: ...

    def remove(self, id: str, namespace: str = "") -> bool: ...

    def search(self, vector: Vectors, k: int = 1, namespace: str = "") -> list[Match]: ...

    def __len__(self) -> int: ...


class _Namespace:
    def __init__(self, dim: int) -> None:
        self.ids: list[str] = []
        self.payloads: list[Any] = []
        self.matrix: Vectors = np.zeros((0, dim), dtype=np.float32)
        self.index: dict[str, int] = {}


class InMemoryStore:
    """Exact search: one matrix product over every vector in the namespace.

    That's simple and plenty fast for tens of thousands of entries. Vectors are expected to be
    L2-normalised, as embedders return them, so the dot product is the cosine similarity.
    """

    def __init__(self, dim: int) -> None:
        if dim < 1:
            raise ValueError("dim must be at least 1")
        self.dim = dim
        self._spaces: dict[str, _Namespace] = {}

    def _check(self, vector: Vectors) -> Vectors:
        v = np.asarray(vector, dtype=np.float32).reshape(-1)
        if v.shape[0] != self.dim:
            raise ValueError(f"expected a vector of length {self.dim}, got {v.shape[0]}")
        return v

    def add(self, id: str, vector: Vectors, payload: Any = None, namespace: str = "") -> None:
        """Add a vector, or replace the one already stored under `id`."""
        v = self._check(vector)
        space = self._spaces.setdefault(namespace, _Namespace(self.dim))
        if id in space.index:
            row = space.index[id]
            space.matrix[row] = v
            space.payloads[row] = payload
            return
        space.index[id] = len(space.ids)
        space.ids.append(id)
        space.payloads.append(payload)
        space.matrix = np.vstack([space.matrix, v[None, :]])

    def remove(self, id: str, namespace: str = "") -> bool:
        space = self._spaces.get(namespace)
        if space is None or id not in space.index:
            return False
        row = space.index.pop(id)
        del space.ids[row]
        del space.payloads[row]
        space.matrix = np.delete(space.matrix, row, axis=0)
        for later in space.ids[row:]:
            space.index[later] -= 1
        if not space.ids:
            del self._spaces[namespace]
        return True

    def search(self, vector: Vectors, k: int = 1, namespace: str = "") -> list[Match]:
        """The `k` most similar vectors in the namespace, most similar first."""
        v = self._check(vector)
        space = self._spaces.get(namespace)
        if space is None or k < 1:
            return []
        scores = space.matrix @ v
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [Match(space.ids[i], float(scores[i]), space.payloads[i]) for i in top]

    def __len__(self) -> int:
        return sum(len(s.ids) for s in self._spaces.values())
