"""
The LLM side of the cache: what a request and an answer look like, and the interface a provider
implements.

A provider is anything with a `name` and a `complete(request) -> Completion` method::

    @register("my-provider")
    class MyProvider:
        name = "my-provider"

        def complete(self, request: Request) -> Completion: ...

Register it with `@register("name")` in this package, or from your own package through the
`semantic_cache.providers` entry point, and create it with `get_provider("name", **settings)`.
The fake provider in `semantic_cache.providers.fake` needs no network or keys, and is what the
tests and examples use.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

Role = Literal["system", "user", "assistant"]
ENTRY_POINT_GROUP = "semantic_cache.providers"


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class Request:
    messages: tuple[Message, ...]
    model: str = "default"
    temperature: float = 0.0
    max_tokens: int | None = None

    @classmethod
    def ask(cls, question: str, system: str | None = None, **kwargs: Any) -> Request:
        """A one-question request, the common case for a cache."""
        messages = [Message("system", system)] if system else []
        return cls((*messages, Message("user", question)), **kwargs)

    @property
    def question(self) -> str:
        """The last user message: the part that's compared when looking for a cached answer."""
        for m in reversed(self.messages):
            if m.role == "user":
                return m.content
        return ""

    @property
    def context(self) -> tuple[Message, ...]:
        """Everything except the last user message. Two requests only share an answer when this
        matches exactly: the same question under a different system prompt is a different request."""
        for i in range(len(self.messages) - 1, -1, -1):
            if self.messages[i].role == "user":
                return self.messages[:i] + self.messages[i + 1 :]
        return self.messages


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    # how long the provider took, as it measured it
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class ProviderError(RuntimeError):
    pass


@runtime_checkable
class Provider(Protocol):
    name: str

    def complete(self, request: Request) -> Completion: ...


ProviderFactory = Callable[..., Provider]
F = TypeVar("F", bound=ProviderFactory)
_REGISTRY: dict[str, ProviderFactory] = {}


def register(name: str) -> Callable[[F], F]:
    """Class decorator: make a provider available under `name`."""

    def deco(factory: F) -> F:
        if name in _REGISTRY and _REGISTRY[name] is not factory:
            raise ValueError(f"a provider called {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def _load_builtins() -> None:
    from semantic_cache.providers import fake  # noqa: F401


def available() -> list[str]:
    _load_builtins()
    return sorted(set(_REGISTRY) | {ep.name for ep in entry_points(group=ENTRY_POINT_GROUP)})


def get_provider(name: str, **settings: Any) -> Provider:
    _load_builtins()
    if name not in _REGISTRY:
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            if ep.name == name:
                _REGISTRY[name] = ep.load()
                break
        else:
            raise ValueError(f"no provider called {name!r}; available: {', '.join(available())}")
    return _REGISTRY[name](**settings)


def count_tokens(text: str) -> int:
    """A rough token count (about four characters a token), for when a provider doesn't say."""
    return max(1, round(len(text) / 4)) if text else 0


__all__: Sequence[str] = [
    "Completion",
    "Message",
    "Provider",
    "ProviderError",
    "Request",
    "available",
    "count_tokens",
    "get_provider",
    "register",
]
