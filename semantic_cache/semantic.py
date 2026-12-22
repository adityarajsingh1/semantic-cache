"""
The semantic cache: answers a question from the cache when a cached question is close enough
in meaning.

A lookup tries an exact match first (same question once case, spacing and trailing punctuation are
ignored), since that's free and always right. Otherwise it embeds the question and takes the
nearest cached question in the same context. If their cosine similarity is at least `threshold`,
that answer is served.

Answers can go stale ("what's the latest version?"), so entries can expire after `ttl_seconds`,
and the cache keeps at most `max_entries`, dropping the least recently used first.

The threshold is the whole trade-off. Too low, and "cancel my order" gets the answer to "cancel my
subscription". Too high, and the cache only catches what the exact cache already would. The
default is a cautious starting point, not a measured one; measure on your own traffic.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable

from semantic_cache.cache import Candidate, Entry, Explanation, context_key, exact_key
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
        max_entries: int = 10_000,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("threshold is a cosine similarity, between -1 and 1")
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive, or None for no expiry")
        self.embedder = embedder or HashingEmbedder()
        self.store = store if store is not None else InMemoryStore(self.embedder.dim)
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        # exact key -> (entry, namespace), least recently used first
        self._entries: OrderedDict[str, tuple[Entry, str]] = OrderedDict()

    def _embed(self, text: str) -> Vectors:
        row: Vectors = self.embedder.embed([text])[0]
        return row

    def expired(self, entry: Entry) -> bool:
        return self.ttl_seconds is not None and self.clock() - entry.created_at >= self.ttl_seconds

    def _drop(self, key: str) -> None:
        _, namespace = self._entries.pop(key)
        self.store.remove(key, namespace=namespace)

    def _live(self, key: str) -> Entry | None:
        """The entry under `key`, marked as just used; None if there's none or it has expired."""
        if key not in self._entries:
            return None
        entry, _ = self._entries[key]
        if self.expired(entry):
            self._drop(key)
            return None
        self._entries.move_to_end(key)
        return entry

    def get(self, request: Request) -> Entry | None:
        entry = self._live(exact_key(request))
        if entry is not None:
            return entry
        vector = self._embed(request.question)
        # a few candidates, in case the nearest ones have expired
        for match in self.store.search(vector, k=5, namespace=context_key(request)):
            if match.score < self.threshold:
                return None
            entry = self._live(match.id)
            if entry is not None:
                return Entry(entry.question, entry.completion, entry.created_at, similarity=match.score)
        return None

    def explain(self, request: Request, k: int = 3) -> Explanation:
        q = request.question
        now = self.clock()
        exact = self._entries.get(exact_key(request))
        if exact is not None and not self.expired(exact[0]):
            return Explanation(
                q,
                "exact hit",
                "the same question was cached, ignoring case, spacing and trailing punctuation",
                self.threshold,
                (Candidate(exact[0].question, 1.0, now - exact[0].created_at),),
            )
        matches = self.store.search(self._embed(q), k=max(k, 5), namespace=context_key(request))
        candidates = []
        for m in matches:
            entry, _ = self._entries[m.id]
            candidates.append(Candidate(entry.question, m.score, now - entry.created_at, self.expired(entry)))
        shown = tuple(candidates[:k])
        live = [c for c in candidates if not c.expired]
        if not candidates:
            return Explanation(q, "miss", "nothing is cached in this context yet", self.threshold)
        if not live:
            return Explanation(q, "miss", "every similar cached answer has expired", self.threshold, shown)
        best = live[0]
        score, limit = f"{best.similarity:.3f}", f"{self.threshold:g}"
        if best.similarity >= self.threshold:
            reason = f"{best.question!r} scores {score}, at or above the threshold {limit}"
            return Explanation(q, "similar hit", reason, self.threshold, shown)
        reason = f"the closest cached question scores {score}, below the threshold {limit}"
        return Explanation(q, "miss", reason, self.threshold, shown)

    def put(self, request: Request, completion: Completion) -> None:
        key = exact_key(request)
        namespace = context_key(request)
        self._entries[key] = (Entry(request.question, completion, self.clock()), namespace)
        self._entries.move_to_end(key)
        self.store.add(key, self._embed(request.question), namespace=namespace)
        while len(self._entries) > self.max_entries:
            self._drop(next(iter(self._entries)))

    def __len__(self) -> int:
        return len(self._entries)
