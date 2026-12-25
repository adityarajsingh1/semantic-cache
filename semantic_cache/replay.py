"""
Replaying a traffic log through a cache, to see what it would save in latency and cost.

The pairs measure whether matching is right; this measures what it's worth. A log is a list of
questions in the order they arrived. Where each question's intent is known (which questions share
an answer), the replay can also count wrong answers served.

Without a real log, `simulate_traffic` makes one from the labelled pairs. Questions that the pairs
say share an answer are one intent, with several phrasings. Requests pick an intent by a
Zipf-like popularity, since a few questions make up most real traffic, then pick one of its
phrasings at random. It's a made-up log, so the hit rate it gives depends on those made-up
choices. Treat the replay as a way to compare caches on the same traffic, not as a forecast.

Cost and provider latency are assumptions too, in `Assumptions`. Lookup time is measured.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from semantic_cache.cache import Cache, CachedLLM, normalize
from semantic_cache.dataset import Pair
from semantic_cache.providers import Completion, Request, count_tokens


@dataclass(frozen=True)
class Assumptions:
    """Made-up numbers for what an LLM call costs. Replace them with your provider's."""

    # USD per million tokens
    input_price: float = 1.0
    output_price: float = 4.0
    # tokens in a typical answer, and how long a provider call takes
    answer_tokens: int = 300
    provider_ms: float = 800.0

    def call_cost(self, question: str) -> float:
        return (count_tokens(question) * self.input_price + self.answer_tokens * self.output_price) / 1e6


@dataclass(frozen=True)
class LoggedRequest:
    question: str
    # questions with the same intent share an answer; None when the log doesn't say
    intent: str | None = None


def intents(pairs: Sequence[Pair]) -> dict[str, list[str]]:
    """Group the pairs' questions by answer: questions joined by a same-answer pair, directly or
    through others, are one intent. Returns intent id -> phrasings."""
    parent: dict[str, str] = {}
    text: dict[str, str] = {}

    def find(q: str) -> str:
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for p in pairs:
        for q in (p.a, p.b):
            key = normalize(q)
            parent.setdefault(key, key)
            text.setdefault(key, q)
        if p.same:
            parent[find(normalize(p.a))] = find(normalize(p.b))
    groups: dict[str, list[str]] = {}
    for key in sorted(parent):
        groups.setdefault(find(key), []).append(text[key])
    return {f"intent-{i:03d}": phrasings for i, (_, phrasings) in enumerate(sorted(groups.items()))}


def simulate_traffic(
    pairs: Sequence[Pair], requests: int = 2000, skew: float = 1.0, seed: int = 0
) -> list[LoggedRequest]:
    """A made-up log: intents chosen with weight 1/rank**skew (ranks shuffled), then a phrasing."""
    if requests < 1:
        raise ValueError("requests must be at least 1")
    groups = intents(pairs)
    if not groups:
        raise ValueError("no questions to simulate traffic from")
    rng = random.Random(seed)
    names = list(groups)
    rng.shuffle(names)
    weights = [1 / (rank + 1) ** skew for rank in range(len(names))]
    picks = rng.choices(names, weights=weights, k=requests)
    return [LoggedRequest(rng.choice(groups[name]), name) for name in picks]


def load_log(path: str | Path) -> list[LoggedRequest]:
    """A JSONL log: {"question": "...", "intent": "..."} per line; intent is optional."""
    log = []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                question = data["question"]
                intent = data.get("intent")
                if not isinstance(question, str) or not question.strip():
                    raise ValueError("question should be a non-empty string")
                if intent is not None and not isinstance(intent, str):
                    raise ValueError("intent should be a string")
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError, ValueError) as e:
                raise ValueError(f"{path}:{lineno}: {e}") from None
            log.append(LoggedRequest(question, intent))
    return log


@dataclass(frozen=True)
class Report:
    name: str
    requests: int
    provider_calls: int
    hits: int
    # hits that served another intent's answer; None if the log has no intents
    wrong_hits: int | None
    cost: float
    cost_without_cache: float
    # per request: measured lookup time plus the assumed provider time on a miss
    latencies_ms: list[float] = field(repr=False)

    @property
    def hit_rate(self) -> float:
        return self.hits / self.requests if self.requests else 0.0

    @property
    def wrong_rate(self) -> float | None:
        """Wrong answers as a share of all requests."""
        return None if self.wrong_hits is None else self.wrong_hits / self.requests

    @property
    def saving(self) -> float:
        if not self.cost_without_cache:
            return 0.0
        saving = 1 - self.cost / self.cost_without_cache
        return 0.0 if abs(saving) < 1e-9 else saving  # no "-0%" from rounding

    def latency(self, q: float) -> float:
        return float(np.percentile(self.latencies_ms, q)) if self.latencies_ms else 0.0


def replay(
    log: Sequence[LoggedRequest],
    cache: Cache | None,
    name: str,
    assumptions: Assumptions = Assumptions(),
) -> Report:
    """Run the log through a cache (None for no cache) in front of a stand-in model."""
    # the stand-in model answers with the request's intent, so a hit can be checked
    intent_of = {r.question: r.intent for r in log}
    answers: dict[str, str | None] = {}

    def answer(request: Request) -> str:
        text = f"answer #{len(answers)}"
        answers[text] = intent_of.get(request.question)
        return text

    class StandIn:
        name = "stand-in"

        def complete(self, request: Request) -> Completion:
            return Completion(answer(request), request.model, latency_ms=assumptions.provider_ms)

    llm = CachedLLM(StandIn(), cache) if cache is not None else None
    known = all(r.intent is not None for r in log)
    hits = wrong = calls = 0
    cost = 0.0
    latencies = []
    for r in log:
        if llm is None:
            calls += 1
            cost += assumptions.call_cost(r.question)
            latencies.append(assumptions.provider_ms)
            continue
        start = time.perf_counter()
        a = llm.ask(r.question)
        elapsed = (time.perf_counter() - start) * 1000
        if a.hit:
            hits += 1
            if known and answers[a.completion.text] != r.intent:
                wrong += 1
            latencies.append(elapsed)
        else:
            calls += 1
            cost += assumptions.call_cost(r.question)
            latencies.append(elapsed + assumptions.provider_ms)
    return Report(
        name=name,
        requests=len(log),
        provider_calls=calls,
        hits=hits,
        wrong_hits=wrong if known else None,
        cost=cost,
        cost_without_cache=sum(assumptions.call_cost(r.question) for r in log),
        latencies_ms=latencies,
    )


def compare(
    log: Sequence[LoggedRequest],
    caches: dict[str, Callable[[], Cache | None]],
    assumptions: Assumptions = Assumptions(),
) -> list[Report]:
    """The same log through each cache, each starting empty."""
    return [replay(log, make(), name, assumptions) for name, make in caches.items()]
