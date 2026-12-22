"""
The cache and the wrapper that puts it in front of an LLM.

`ExactCache` only matches a question that's the same once case, spacing and the final
punctuation are ignored ("What is RAG?" and "what is rag"). It's the baseline the semantic
cache (`semantic_cache.semantic`) is measured against: anything semantic matching adds has to
beat it.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Protocol

from semantic_cache.providers import Completion, Provider, Request

_SPACES = re.compile(r"\s+")
_TRAILING = re.compile(r"[\s?!.,;:]+$")


def normalize(text: str) -> str:
    """Case, spacing, unicode forms and trailing punctuation don't change what's being asked."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return _TRAILING.sub("", _SPACES.sub(" ", text).strip())


def context_key(request: Request) -> str:
    """Identifies everything about a request except its question: model, settings and the other
    messages. Answers are only shared between requests with the same context key."""
    data = {
        "model": request.model,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "context": [[m.role, m.content] for m in request.context],
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def exact_key(request: Request) -> str:
    return f"{context_key(request)}:{normalize(request.question)}"


@dataclass(frozen=True)
class Entry:
    question: str
    completion: Completion
    created_at: float
    # how close the cached question was to the one asked: 1.0 for an exact match
    similarity: float = 1.0


@dataclass(frozen=True)
class Candidate:
    """A cached question the lookup considered."""

    question: str
    similarity: float
    age_seconds: float
    expired: bool = False


@dataclass(frozen=True)
class Explanation:
    question: str
    # "exact hit", "similar hit", "miss" or "not cached"
    decision: str
    reason: str
    threshold: float | None = None
    candidates: tuple[Candidate, ...] = ()

    @property
    def hit(self) -> bool:
        return self.decision.endswith("hit")

    def __str__(self) -> str:
        lines = [f"{self.decision}: {self.reason}"]
        for c in self.candidates:
            note = " (expired)" if c.expired else ""
            lines.append(f"  {c.similarity:.3f}  {c.question!r}, cached {c.age_seconds:.0f}s ago{note}")
        return "\n".join(lines)


class Cache(Protocol):
    def get(self, request: Request) -> Entry | None: ...

    def put(self, request: Request, completion: Completion) -> None: ...

    def explain(self, request: Request, k: int = 3) -> Explanation:
        """What `get` would decide for this request, and why, without changing the cache."""
        ...

    def __len__(self) -> int: ...


class ExactCache:
    """Matches normalized questions exactly. Keeps the `max_entries` most recently used answers."""

    def __init__(self, max_entries: int = 10_000) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.max_entries = max_entries
        self._entries: OrderedDict[str, Entry] = OrderedDict()

    def get(self, request: Request) -> Entry | None:
        key = exact_key(request)
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
        return entry

    def explain(self, request: Request, k: int = 3) -> Explanation:
        entry = self._entries.get(exact_key(request))
        if entry is None:
            return Explanation(request.question, "miss", "no cached question matches it exactly")
        age = time.time() - entry.created_at
        return Explanation(
            request.question,
            "exact hit",
            "the same question was cached, ignoring case, spacing and trailing punctuation",
            candidates=(Candidate(entry.question, 1.0, age),),
        )

    def put(self, request: Request, completion: Completion) -> None:
        key = exact_key(request)
        self._entries[key] = Entry(request.question, completion, time.time())
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)


@dataclass
class Stats:
    requests: int = 0
    hits: int = 0
    # tokens and provider time the hits would have cost, going by the cached answers
    tokens_saved: int = 0
    provider_ms_saved: float = 0.0
    # time spent looking things up in the cache, hits and misses alike
    lookup_ms: float = 0.0

    @property
    def misses(self) -> int:
        return self.requests - self.hits

    @property
    def hit_rate(self) -> float:
        return self.hits / self.requests if self.requests else 0.0


@dataclass(frozen=True)
class Answer:
    completion: Completion
    hit: bool
    # the question the cached answer was for, on a hit, and how similar it was to this one
    matched: str | None = None
    similarity: float | None = None
    lookup_ms: float = 0.0


@dataclass
class CachedLLM:
    """An LLM with a cache in front: answers from the cache when it can, otherwise asks the
    provider and stores the answer."""

    provider: Provider
    cache: Cache = field(default_factory=ExactCache)
    # answers to requests above this temperature are meant to vary, so they aren't cached by default
    max_temperature: float = 0.0
    stats: Stats = field(default_factory=Stats)

    def cacheable(self, request: Request) -> bool:
        return bool(request.question.strip()) and request.temperature <= self.max_temperature

    def complete(self, request: Request) -> Answer:
        self.stats.requests += 1
        if not self.cacheable(request):
            return Answer(self.provider.complete(request), hit=False)
        start = time.perf_counter()
        entry = self.cache.get(request)
        lookup_ms = (time.perf_counter() - start) * 1000
        self.stats.lookup_ms += lookup_ms
        if entry is not None:
            c = entry.completion
            self.stats.hits += 1
            self.stats.tokens_saved += c.input_tokens + c.output_tokens
            self.stats.provider_ms_saved += c.latency_ms
            return Answer(
                c, hit=True, matched=entry.question, similarity=entry.similarity, lookup_ms=lookup_ms
            )
        completion = self.provider.complete(request)
        self.cache.put(request, completion)
        return Answer(completion, hit=False, lookup_ms=lookup_ms)

    def explain(self, request: Request, k: int = 3) -> Explanation:
        """What `complete` would do with this request from the cache, and why. Changes nothing."""
        if not request.question.strip():
            return Explanation(request.question, "not cached", "there's no question to look up")
        if request.temperature > self.max_temperature:
            return Explanation(
                request.question,
                "not cached",
                f"temperature {request.temperature:g} is above max_temperature {self.max_temperature:g}, "
                "so the answer is meant to vary",
            )
        return self.cache.explain(request, k)

    def ask(self, question: str, system: str | None = None, model: str = "default") -> Answer:
        return self.complete(Request.ask(question, system=system, model=model))
