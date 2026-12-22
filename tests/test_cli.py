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
