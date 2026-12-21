"""Stop paying twice for the same LLM answer."""

from semantic_cache.cache import Answer, CachedLLM, ExactCache, Stats, normalize
from semantic_cache.providers import Completion, Message, Request, get_provider

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "CachedLLM",
    "Completion",
    "ExactCache",
    "Message",
    "Request",
    "Stats",
    "get_provider",
    "normalize",
]
