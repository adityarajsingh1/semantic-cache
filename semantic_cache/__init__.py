"""Stop paying twice for the same LLM answer."""

from semantic_cache.cache import Answer, CachedLLM, ExactCache, Explanation, Stats, normalize
from semantic_cache.providers import Completion, Message, Request, get_provider
from semantic_cache.semantic import SemanticCache

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "CachedLLM",
    "Completion",
    "ExactCache",
    "Explanation",
    "Message",
    "Request",
    "SemanticCache",
    "Stats",
    "get_provider",
    "normalize",
]
