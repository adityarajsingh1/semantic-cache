"""A provider that answers locally, for tests and for trying the cache without an API key."""

from __future__ import annotations

from collections.abc import Callable

from semantic_cache.providers import Completion, Request, count_tokens, register


def echo(request: Request) -> str:
    return f"answer to: {request.question}"


@register("fake")
class FakeLLM:
    """Answers with `reply` (a string, or a function of the request) and records every request.

    It doesn't sleep. `latency_ms` is reported as if each call took that long, so benchmarks that
    use it are about the cache's bookkeeping, not about real model latency.
    """

    name = "fake"

    def __init__(self, reply: str | Callable[[Request], str] = echo, latency_ms: float = 800.0) -> None:
        self.reply = reply
        self.latency_ms = latency_ms
        self.calls: list[Request] = []

    def complete(self, request: Request) -> Completion:
        self.calls.append(request)
        text = self.reply(request) if callable(self.reply) else self.reply
        prompt = "\n".join(m.content for m in request.messages)
        return Completion(
            text=text,
            model=request.model,
            input_tokens=count_tokens(prompt),
            output_tokens=count_tokens(text),
            latency_ms=self.latency_ms,
        )
