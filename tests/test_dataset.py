import json
import re

import pytest

from semantic_cache.dataset import DatasetError, Pair, load_pairs, parse_pair, summarize

GOOD = {
    "id": "support-001",
    "a": "How do I reset my password?",
    "b": "forgot my password, what now",
    "same": True,
    "kind": "paraphrase",
    "domain": "support",
}


def test_a_good_pair():
    assert parse_pair(GOOD) == Pair(**GOOD)
    assert parse_pair(GOOD | {"note": "close call"}).note == "close call"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"colour": "red"}, "unknown field(s): colour"),
        ({"id": "Support-1"}, "should look like 'support-001'"),
        ({"id": "billing-001"}, "should start with its domain, 'support'"),
        ({"b": "  "}, "both questions need text"),
        ({"b": "how do i reset my password"}, "the same once normalized"),
        ({"kind": "synonym"}, "unknown kind 'synonym'"),
        ({"same": False}, "a paraphrase pair should be labelled same"),
        ({"kind": "near-miss"}, "a near-miss pair should be labelled different"),
        ({"same": "yes"}, "same should be true or false"),
        ({"a": 3}, "a should be a string"),
    ],
)
def test_bad_pairs(change, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        parse_pair(GOOD | change)


def test_missing_fields():
    with pytest.raises(ValueError, match="missing field\\(s\\): domain, kind"):
        parse_pair({k: v for k, v in GOOD.items() if k not in ("kind", "domain")})
    with pytest.raises(ValueError, match="JSON object"):
        parse_pair([1, 2])


def test_every_problem_in_a_file_is_reported_with_its_line(tmp_path):
    path = tmp_path / "pairs.jsonl"
    flipped = GOOD | {"id": "support-002", "a": GOOD["b"], "b": GOOD["a"]}
    lines = [
        json.dumps(GOOD),
        "",
        "{not json",
        json.dumps(GOOD | {"b": "something else entirely"}),
        json.dumps(flipped),
        json.dumps(GOOD | {"id": "support-003", "kind": "related"}),
    ]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(DatasetError) as e:
        load_pairs(path)
    message = str(e.value)
    assert "pairs.jsonl:3: not valid JSON" in message
    assert "pairs.jsonl:4: id support-001 is already used on line 1" in message
    assert "pairs.jsonl:5: the same two questions are already on line 1" in message
    assert "pairs.jsonl:6: a related pair should be labelled different" in message


def test_summarize():
    pairs = [
        parse_pair(GOOD),
        parse_pair(GOOD | {"id": "tech-001", "domain": "tech", "same": False, "kind": "near-miss"}),
    ]
    s = summarize(pairs)
    assert (s.pairs, s.same) == (2, 1)
    assert s.by_kind == {"paraphrase": 1, "near-miss": 1}
    assert s.by_domain == {"support": 1, "tech": 1}


def test_the_shipped_pairs_load():
    pairs = load_pairs()
    s = summarize(pairs)
    assert s.pairs >= 50
    # both labels are well represented, and so are the hard different-answer pairs
    assert 0.3 < s.same / s.pairs < 0.7
    assert s.by_kind.get("near-miss", 0) >= 20
