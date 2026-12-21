import pytest

from semantic_cache.providers import Completion, Message, Request, available, get_provider, register
from semantic_cache.providers.fake import FakeLLM


def test_request_question_and_context():
    r = Request(
        (
            Message("system", "be brief"),
            Message("user", "first"),
            Message("assistant", "ok"),
            Message("user", "second"),
        )
    )
    assert r.question == "second"
    assert [m.content for m in r.context] == ["be brief", "first", "ok"]
    assert Request((Message("system", "only"),)).question == ""


def test_fake_llm():
    fake = FakeLLM(reply=lambda r: r.question.upper(), latency_ms=5)
    c = fake.complete(Request.ask("hello there", model="m"))
    assert (c.text, c.model, c.latency_ms) == ("HELLO THERE", "m", 5)
    assert c.input_tokens > 0 and c.output_tokens > 0
    assert len(fake.calls) == 1


def test_registry():
    assert "fake" in available()
    assert isinstance(get_provider("fake", reply="x"), FakeLLM)
    with pytest.raises(ValueError, match="no provider called 'nope'"):
        get_provider("nope")


def test_a_name_can_only_be_taken_once():
    @register("test-provider")
    class One:
        name = "test-provider"

        def complete(self, request: Request) -> Completion:
            return Completion("1", request.model)

    with pytest.raises(ValueError, match="already registered"):

        @register("test-provider")
        class Two(One):
            pass
