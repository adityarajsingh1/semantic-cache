"""
Measuring how well the matching works, on the labelled question pairs.

Each pair is treated as a tiny cache: the answer to `a` is cached, and `b` is asked. At a given
threshold the cache serves that answer when the two questions' similarity is at least the
threshold. Then:

- a **hit** is serving the answer for a pair labelled same: the saving the cache is for;
- a **false hit** is serving it for a pair labelled different: a wrong answer, sent to a user.

`hit_rate` is the share of same-answer pairs served, and `false_hit_rate` the share of
different-answer pairs served. These are rates over the pairs, not over traffic. How often real
traffic hits depends on how often people repeat themselves, which the replay benchmark measures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from semantic_cache.cache import normalize
from semantic_cache.dataset import KINDS, Pair
from semantic_cache.embedders import Embedder


@dataclass(frozen=True)
class Scored:
    pair: Pair
    similarity: float


def score_pairs(pairs: Sequence[Pair], embedder: Embedder) -> list[Scored]:
    """The similarity of each pair's two questions, as the semantic cache would see it."""
    if not pairs:
        return []
    a = embedder.embed([p.a for p in pairs])
    b = embedder.embed([p.b for p in pairs])
    sims = np.einsum("ij,ij->i", a, b)
    return [Scored(p, float(s)) for p, s in zip(pairs, sims, strict=True)]


@dataclass(frozen=True)
class KindResult:
    pairs: int
    served: int

    @property
    def served_rate(self) -> float:
        return self.served / self.pairs if self.pairs else 0.0


@dataclass(frozen=True)
class Result:
    name: str
    threshold: float | None
    same_pairs: int
    different_pairs: int
    hits: int
    false_hits: int
    by_kind: dict[str, KindResult]

    @property
    def hit_rate(self) -> float:
        return self.hits / self.same_pairs if self.same_pairs else 0.0

    @property
    def false_hit_rate(self) -> float:
        return self.false_hits / self.different_pairs if self.different_pairs else 0.0

    @property
    def precision(self) -> float | None:
        """Of the answers served, the share that were right; None if nothing was served."""
        served = self.hits + self.false_hits
        return self.hits / served if served else None


def _result(name: str, threshold: float | None, pairs: Sequence[Pair], served: Sequence[bool]) -> Result:
    by_kind = {}
    for kind in KINDS:
        flags = [s for p, s in zip(pairs, served, strict=True) if p.kind == kind]
        if flags:
            by_kind[kind] = KindResult(len(flags), sum(flags))
    return Result(
        name=name,
        threshold=threshold,
        same_pairs=sum(p.same for p in pairs),
        different_pairs=sum(not p.same for p in pairs),
        hits=sum(s for p, s in zip(pairs, served, strict=True) if p.same),
        false_hits=sum(s for p, s in zip(pairs, served, strict=True) if not p.same),
        by_kind=by_kind,
    )


def at_threshold(scored: Sequence[Scored], threshold: float, name: str = "semantic") -> Result:
    return _result(name, threshold, [s.pair for s in scored], [s.similarity >= threshold for s in scored])


def exact_baseline(pairs: Sequence[Pair]) -> Result:
    """What the exact cache would do: serve only when the normalized questions are identical."""
    return _result("exact", None, pairs, [normalize(p.a) == normalize(p.b) for p in pairs])
