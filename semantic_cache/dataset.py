"""
Labelled question pairs: two questions, and whether one cached answer would be right for both.

It's what the cache is measured against. One JSON object per line::

    {"id": "support-001", "a": "How do I reset my password?", "b": "forgot my password, what now",
     "same": true, "kind": "paraphrase", "domain": "support"}

`same` is the label that matters: would the answer to `a` be a correct answer to `b`? Not "are
they about the same thing". `kind` says what makes the pair interesting:

- same answer: `paraphrase` (different words), `typo` (misspelt or mangled);
- different answer: `near-miss` (looks alike, one detail changes the answer: an entity, a number,
  a negation, a time), `related` (same topic, a different question), `unrelated`.

`note` is optional, for a close call. See docs/dataset.md for how to label and add pairs.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from semantic_cache.cache import normalize

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "datasets" / "pairs.jsonl"
SAME_KINDS = ("paraphrase", "typo")
DIFFERENT_KINDS = ("near-miss", "related", "unrelated")
KINDS = SAME_KINDS + DIFFERENT_KINDS
ID_PATTERN = re.compile(r"^[a-z]+-\d{3}$")
FIELDS = {"id", "a", "b", "same", "kind", "domain", "note"}


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class Pair:
    id: str
    a: str
    b: str
    same: bool
    kind: str
    domain: str
    note: str = ""


def parse_pair(data: Any) -> Pair:
    """A pair from one decoded JSON line; raises ValueError naming every problem."""
    if not isinstance(data, dict):
        raise ValueError("each line should be a JSON object")
    problems = []
    unknown = sorted(set(data) - FIELDS)
    if unknown:
        problems.append(f"unknown field(s): {', '.join(unknown)}")
    missing = sorted({"id", "a", "b", "same", "kind", "domain"} - set(data))
    if missing:
        problems.append(f"missing field(s): {', '.join(missing)}")
    if problems:
        raise ValueError("; ".join(problems))
    for name in ("id", "a", "b", "kind", "domain", "note"):
        if name in data and not isinstance(data[name], str):
            problems.append(f"{name} should be a string")
    if not isinstance(data["same"], bool):
        problems.append("same should be true or false")
    if problems:
        raise ValueError("; ".join(problems))
    pair = Pair(**data)
    if not ID_PATTERN.match(pair.id):
        problems.append(f"id {pair.id!r} should look like 'support-001'")
    elif not pair.id.startswith(pair.domain + "-"):
        problems.append(f"id {pair.id!r} should start with its domain, {pair.domain!r}")
    if not pair.a.strip() or not pair.b.strip():
        problems.append("both questions need text")
    elif normalize(pair.a) == normalize(pair.b):
        problems.append("the two questions are the same once normalized; the exact cache covers that")
    if pair.kind not in KINDS:
        problems.append(f"unknown kind {pair.kind!r}; kinds are {', '.join(KINDS)}")
    elif pair.same != (pair.kind in SAME_KINDS):
        want = "same" if pair.kind in SAME_KINDS else "different"
        problems.append(f"a {pair.kind} pair should be labelled {want}")
    if problems:
        raise ValueError("; ".join(problems))
    return pair


def load_pairs(path: str | Path = DEFAULT_PATH) -> list[Pair]:
    """Read and check the whole file. Every problem is reported at once, with its line number."""
    path = Path(path)
    pairs: list[Pair] = []
    problems: list[str] = []
    ids: dict[str, int] = {}
    seen: dict[frozenset[str], int] = {}
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                pair = parse_pair(json.loads(line))
            except json.JSONDecodeError as e:
                problems.append(f"{path}:{lineno}: not valid JSON ({e.msg})")
                continue
            except (TypeError, ValueError) as e:
                problems.append(f"{path}:{lineno}: {e}")
                continue
            if pair.id in ids:
                problems.append(f"{path}:{lineno}: id {pair.id} is already used on line {ids[pair.id]}")
            ids.setdefault(pair.id, lineno)
            key = frozenset({normalize(pair.a), normalize(pair.b)})
            if key in seen:
                problems.append(f"{path}:{lineno}: the same two questions are already on line {seen[key]}")
            seen.setdefault(key, lineno)
            pairs.append(pair)
    if problems:
        raise DatasetError("\n".join(problems))
    return pairs


@dataclass(frozen=True)
class Summary:
    pairs: int
    same: int
    by_kind: dict[str, int]
    by_domain: dict[str, int]


def summarize(pairs: Sequence[Pair]) -> Summary:
    return Summary(
        pairs=len(pairs),
        same=sum(p.same for p in pairs),
        by_kind=dict(Counter(p.kind for p in pairs)),
        by_domain=dict(Counter(p.domain for p in pairs)),
    )
