"""The `semantic-cache` command: try the matching on your own questions without writing code."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from semantic_cache import __version__
from semantic_cache.cache import Cache
from semantic_cache.dataset import DEFAULT_PATH, DIFFERENT_KINDS, SAME_KINDS, load_pairs, summarize
from semantic_cache.embedders import available_embedders, get_embedder, similarity
from semantic_cache.evaluate import Result
from semantic_cache.providers import Completion, Request
from semantic_cache.semantic import DEFAULT_THRESHOLD, SemanticCache


def read_questions(path: str) -> list[str]:
    """One question per line; blank lines and lines starting with # are skipped."""
    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def similarity_cmd(args: argparse.Namespace) -> int:
    print(f"{similarity(get_embedder(args.embedder), args.a, args.b):.3f}")
    return 0


def explain_cmd(args: argparse.Namespace) -> int:
    cache = SemanticCache(get_embedder(args.embedder), threshold=args.threshold)
    for q in read_questions(args.known):
        cache.put(Request.ask(q), Completion(f"(cached answer to {q!r})", "none"))
    print(cache.explain(Request.ask(args.question), k=args.k))
    return 0


def dataset_cmd(args: argparse.Namespace) -> int:
    s = summarize(load_pairs(args.pairs))
    print(f"{s.pairs} pairs: {s.same} with the same answer, {s.pairs - s.same} with different answers\n")
    print("| kind | answer | pairs |\n|---|---|---|")
    for kind in SAME_KINDS + DIFFERENT_KINDS:
        label = "same" if kind in SAME_KINDS else "different"
        print(f"| {kind} | {label} | {s.by_kind.get(kind, 0)} |")
    print("\n| domain | pairs |\n|---|---|")
    for domain, n in sorted(s.by_domain.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"| {domain} | {n} |")
    return 0


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def _row(r: Result) -> str:
    t = "exact" if r.threshold is None else f"{r.threshold:.2f}"
    return (
        f"| {t} | {r.hits}/{r.same_pairs} ({_pct(r.hit_rate)}) "
        f"| {r.false_hits}/{r.different_pairs} ({_pct(r.false_hit_rate)}) | {_pct(r.precision)} |"
    )


def evaluate_cmd(args: argparse.Namespace) -> int:
    from semantic_cache.evaluate import (
        at_threshold,
        best_threshold,
        exact_baseline,
        score_pairs,
        separation,
        sweep,
    )

    pairs = load_pairs(args.pairs)
    scored = score_pairs(pairs, get_embedder(args.embedder))
    print(f"{len(pairs)} labelled pairs, embedder: {args.embedder}")
    print(f"separation (chance a same pair outscores a different one): {separation(scored):.2f}\n")
    print("| threshold | hits (same pairs served) | false hits (different pairs served) | precision |")
    print("|---|---|---|---|")
    print(_row(exact_baseline(pairs)))
    for r in sweep(scored):
        print(_row(r))
    best = best_threshold(scored, args.max_false_hits)
    print(f"\nmost hits with false hits at or under {args.max_false_hits:.0%}:")
    print(_row(best))
    chosen = at_threshold(scored, args.threshold)
    print(f"\nby kind at threshold {args.threshold:g} (share of pairs whose cached answer is served):")
    print("| kind | should be served? | served |\n|---|---|---|")
    for kind, k in chosen.by_kind.items():
        should = "yes" if kind in SAME_KINDS else "no"
        print(f"| {kind} | {should} | {k.served}/{k.pairs} ({_pct(k.served_rate)}) |")
    return 0


def replay_cmd(args: argparse.Namespace) -> int:
    from semantic_cache.cache import ExactCache
    from semantic_cache.replay import Assumptions, compare, load_log, simulate_traffic

    a = Assumptions(args.input_price, args.output_price, args.answer_tokens, args.provider_ms)
    if args.log:
        log = load_log(args.log)
        print(f"{len(log)} requests from {args.log}")
    else:
        log = simulate_traffic(load_pairs(args.pairs), args.requests, args.skew, args.seed)
        print(f"{len(log)} simulated requests (seed {args.seed}, skew {args.skew:g}) from the labelled pairs")
    print(
        f"assumed: ${a.input_price:g}/${a.output_price:g} per million input/output tokens, "
        f"{a.answer_tokens} tokens an answer, {a.provider_ms:g} ms a provider call\n"
    )
    embedder = get_embedder(args.embedder)
    caches: dict[str, Callable[[], Cache | None]] = {
        "no cache": lambda: None,
        "exact": ExactCache,
        f"semantic {args.threshold:g} ({args.embedder})": lambda: SemanticCache(
            embedder, threshold=args.threshold
        ),
    }
    print("| cache | provider calls | hit rate | wrong answers | cost (assumed) | saving | median / p95 |")
    print("|---|---|---|---|---|---|---|")
    for r in compare(log, caches, a):
        wrong = "unknown" if r.wrong_hits is None else f"{r.wrong_hits} ({_pct(r.wrong_rate)})"
        print(
            f"| {r.name} | {r.provider_calls} | {_pct(r.hit_rate)} | {wrong} "
            f"| ${r.cost:.3f} | {_pct(r.saving)} | {r.latency(50):.2f} / {r.latency(95):.0f} ms |"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="semantic-cache",
        description="Answer repeated questions from a cache, even when they're reworded.",
    )
    parser.add_argument("--version", action="version", version=f"semantic-cache {__version__}")
    parser.add_argument("--embedder", default="hashing", help=f"one of: {', '.join(available_embedders())}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("similarity", help="how similar two questions are, from -1 to 1")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=similarity_cmd)

    p = sub.add_parser("explain", help="would this question hit a cache of these questions, and why")
    p.add_argument("question")
    p.add_argument("--known", required=True, help="a file of cached questions, one per line (- for stdin)")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("-k", type=int, default=3, help="how many of the closest questions to show (default 3)")
    p.set_defaults(func=explain_cmd)

    p = sub.add_parser("evaluate", help="measure hits and false hits on the labelled pairs")
    p.add_argument("--pairs", default=str(DEFAULT_PATH), help="the JSONL file (default: the built-in pairs)")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="for the by-kind table")
    p.add_argument(
        "--max-false-hits", type=float, default=0.01, metavar="SHARE", help="false-hit limit (default 0.01)"
    )
    p.set_defaults(func=evaluate_cmd)

    p = sub.add_parser(
        "replay", help="replay traffic through no cache, the exact cache and the semantic cache"
    )
    p.add_argument("--log", help="a JSONL log of {question, intent}; default: simulate one from the pairs")
    p.add_argument("--pairs", default=str(DEFAULT_PATH), help="the pairs to simulate traffic from")
    p.add_argument("--requests", type=int, default=500, help="simulated requests (default 500)")
    p.add_argument("--skew", type=float, default=1.0, help="how much popular questions dominate (default 1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="for the semantic cache")
    p.add_argument("--input-price", type=float, default=1.0, help="USD per million input tokens (assumed: 1)")
    p.add_argument(
        "--output-price", type=float, default=4.0, help="USD per million output tokens (assumed: 4)"
    )
    p.add_argument("--answer-tokens", type=int, default=300, help="tokens in an answer (assumed: 300)")
    p.add_argument("--provider-ms", type=float, default=800.0, help="ms a provider call takes (assumed: 800)")
    p.set_defaults(func=replay_cmd)

    p = sub.add_parser("dataset", help="check a labelled pairs file and count it by kind and domain")
    p.add_argument("--pairs", default=str(DEFAULT_PATH), help="the JSONL file (default: the built-in pairs)")
    p.set_defaults(func=dataset_cmd)

    args = parser.parse_args(argv)
    try:
        code: int = args.func(args)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return code
