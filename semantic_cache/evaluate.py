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


def sweep(scored: Sequence[Scored], thresholds: Sequence[float] | None = None) -> list[Result]:
    """Results at each threshold, lowest first; by default 0.50 to 1.00 in steps of 0.05."""
    if thresholds is None:
        thresholds = [round(0.5 + 0.05 * i, 2) for i in range(11)]
    return [at_threshold(scored, t) for t in sorted(thresholds)]


def best_threshold(scored: Sequence[Scored], max_false_hit_rate: float = 0.01) -> Result:
    """The lowest threshold, and so the most hits, whose false-hit rate stays within the limit.

    Every similarity in the data is a candidate. If no threshold that serves anything keeps within
    the limit, the result serves nothing: a threshold just above the highest similarity.
    """
    if not 0.0 <= max_false_hit_rate <= 1.0:
        raise ValueError("max_false_hit_rate is a share, between 0 and 1")
    candidates = sorted({s.similarity for s in scored})
    for t in candidates:
        r = at_threshold(scored, t)
        if r.false_hit_rate <= max_false_hit_rate:
            return r
    return at_threshold(scored, (candidates[-1] if candidates else 1.0) + 1e-6)


def separation(scored: Sequence[Scored]) -> float:
    """The chance that a random same-answer pair scores higher than a random different-answer pair
    (ties count half): the area under the ROC curve. 1.0 means some threshold separates them
    perfectly, 0.5 is no better than chance, and below 0.5 the scores point the wrong way."""
    same = np.array([s.similarity for s in scored if s.pair.same])
    different = np.array([s.similarity for s in scored if not s.pair.same])
    if not len(same) or not len(different):
        raise ValueError("need pairs with both labels")
    diff = same[:, None] - different[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)
