import pytest

from semantic_cache.cli import main, read_questions


@pytest.fixture
def known(tmp_path):
    path = tmp_path / "known.txt"
    path.write_text("How do I cancel my order?\n\n# not a question\nWhat are your opening hours?\n")
    return str(path)


def test_read_questions(known):
    assert read_questions(known) == ["How do I cancel my order?", "What are your opening hours?"]


def test_similarity(capsys):
    assert main(["similarity", "What is RAG?", "what is rag"]) == 0
    assert capsys.readouterr().out == "1.000\n"


def test_explain_a_miss(known, capsys):
    assert main(["explain", "How do I cancel my subscription?", "--known", known]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("miss: the closest cached question scores 0.7")
    assert out[0].endswith("below the threshold 0.85")
    assert "'How do I cancel my order?'" in out[1]
    assert len(out) == 3


def test_explain_with_a_lower_threshold(known, capsys):
    assert (
        main(
            ["explain", "How do I cancel my subscription?", "--known", known, "--threshold", "0.7", "-k", "1"]
        )
        == 0
    )
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("similar hit: 'How do I cancel my order?' scores 0.7")
    assert len(out) == 2


def test_errors_are_reported_plainly(tmp_path, capsys):
    assert main(["explain", "hi", "--known", str(tmp_path / "missing.txt")]) == 1
    assert capsys.readouterr().err.startswith("error: ")
    assert main(["--embedder", "nope", "similarity", "a", "b"]) == 1
    assert "no embedder called 'nope'" in capsys.readouterr().err


def test_dataset(capsys):
    assert main(["dataset"]) == 0
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert first.endswith("with different answers") and "with the same answer" in first
    assert "| near-miss | different |" in out
    assert "| support |" in out


def test_dataset_problems_are_reported(tmp_path, capsys):
    path = tmp_path / "pairs.jsonl"
    path.write_text('{"id": "x"}\n')
    assert main(["dataset", "--pairs", str(path)]) == 1
    assert "pairs.jsonl:1: missing field(s)" in capsys.readouterr().err


def test_evaluate(capsys):
    assert main(["evaluate"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].endswith("labelled pairs, embedder: hashing")
    assert lines[1].startswith("separation (chance a same pair outscores a different one): 0.")
    assert "| exact | 0/" in out
    assert "| 0.50 |" in out and "| 1.00 |" in out
    assert "most hits with false hits at or under 1%:" in out
    assert "by kind at threshold 0.85" in out
    assert "| near-miss | no |" in out


def test_evaluate_options(tmp_path, capsys):
    path = tmp_path / "pairs.jsonl"
    path.write_text(
        '{"id": "t-001", "a": "reset my password", "b": "reset my pasword", "same": true, '
        '"kind": "typo", "domain": "t"}\n'
        '{"id": "t-002", "a": "cancel my order", "b": "cancel my subscription", "same": false, '
        '"kind": "near-miss", "domain": "t"}\n'
    )
    assert main(["evaluate", "--pairs", str(path), "--threshold", "0.5", "--max-false-hits", "1"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "2 labelled pairs, embedder: hashing"
    assert "by kind at threshold 0.5" in out
    assert "| typo | yes | 1/1 (100%) |" in out


def test_replay_simulated(capsys):
    assert main(["replay", "--requests", "200"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("200 simulated requests (seed 0, skew 1) from the labelled pairs")
    assert (
        "assumed: $1/$4 per million input/output tokens, 300 tokens an answer, 800 ms a provider call" in out
    )
    assert "| no cache | 200 | 0% | 0 (0%) |" in out
    assert "| exact | " in out and "| semantic 0.85 (hashing) | " in out


def test_replay_a_log(tmp_path, capsys):
    path = tmp_path / "log.jsonl"
    path.write_text('{"question": "hi"}\n{"question": "Hi!"}\n')
    assert main(["replay", "--log", str(path), "--provider-ms", "100"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"2 requests from {path}")
    assert "| exact | 1 | 50% | unknown |" in out
