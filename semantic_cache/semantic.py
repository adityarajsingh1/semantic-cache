"""
The semantic cache: answers a question from the cache when a cached question is close enough
in meaning.

A lookup tries an exact match first (same question once case, spacing and trailing punctuation are
ignored), since that's free and always right. Otherwise it embeds the question and takes the
nearest cached question in the same context. If their cosine similarity is at least `threshold`,
that answer is served.

The threshold is the whole trade-off. Too low, and "cancel my order" gets the answer to "cancel my
subscription". Too high, and the cache only catches what the exact cache already would. The
default is a cautious starting point, not a measured one; measure on your own traffic.
"""

from __future__ import annotations

import time

from semantic_cache.cache import Entry, context_key, exact_key
from semantic_cache.embedders import Embedder, HashingEmbedder, Vectors
from semantic_cache.providers import Completion, Request
from semantic_cache.stores import InMemoryStore, VectorStore

DEFAULT_THRESHOLD = 0.85


class SemanticCache:
    def __init__(
        self,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("threshold is a cosine similarity, between -1 and 1")
        self.embedder = embedder or HashingEmbedder()
        self.store = store if store is not None else InMemoryStore(self.embedder.dim)
        self.threshold = threshold
        # exact key -> entry, for the free exact-match check and for counting
        self._entries: dict[str, Entry] = {}

    def _embed(self, text: str) -> Vectors:
        row: Vectors = self.embedder.embed([text])[0]
        return row

    def get(self, request: Request) -> Entry | None:
        key = exact_key(request)
        if key in self._entries:
            return self._entries[key]
        vector = self._embed(request.question)
        matches = self.store.search(vector, k=1, namespace=context_key(request))
        if not matches or matches[0].score < self.threshold:
            return None
        entry = self._entries[matches[0].id]
        return Entry(entry.question, entry.completion, entry.created_at, similarity=matches[0].score)

    def put(self, request: Request, completion: Completion) -> None:
        key = exact_key(request)
        entry = Entry(request.question, completion, time.time())
        self._entries[key] = entry
        self.store.add(key, self._embed(request.question), namespace=context_key(request))

    def __len__(self) -> int:
        return len(self._entries)
