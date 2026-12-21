# semantic-cache

People ask the same thing in different words: "how do I reset my password", "forgot my password, what now?", "password reset steps". An app that sends each of those to an LLM pays for the same answer three times and makes the user wait three times. semantic-cache sits in front of the model, recognises questions that mean the same thing, and answers them from a cache.

The hard part isn't the cache, it's knowing when two questions really are the same. "How do I cancel my order" and "how do I cancel my subscription" look alike and need different answers. Serving the wrong cached answer is worse than paying for a new one. So the goal is a cache that measures itself: hit rate, how often a hit was the wrong answer, and how much latency and money it saved, on real labelled data.

## Status

Just started. What exists so far:

- **An exact-match cache** that ignores case, spacing and trailing punctuation. It's the baseline: anything the semantic version adds has to beat it.
- **A wrapper** (`CachedLLM`) that answers from the cache when it can and keeps count of hits, tokens and provider time saved.
- **A provider interface** with one `complete()` method, and a fake LLM so everything runs without an API key.

Semantic matching, the labelled dataset and the measurements come next.

## Trying it

```bash
pip install -e ".[dev]"
```

```python
from semantic_cache import CachedLLM
from semantic_cache.providers.fake import FakeLLM

llm = CachedLLM(FakeLLM())
llm.ask("What is RAG?").hit  # False: the provider answered
llm.ask("what is rag").hit  # True: same question once case and punctuation are ignored
llm.stats.hit_rate  # 0.5
```

Two requests only share an answer when everything except the question matches: the model, the settings, the system prompt and any earlier turns. The same question under a different system prompt is a different request. Requests with a temperature above 0 aren't cached by default, since their answers are meant to vary. Pass `max_temperature` to change that.

## Development

```bash
pip install -e ".[dev]"
pre-commit install     # optional
pytest
```

CI runs ruff, mypy (strict) and the tests on Python 3.10 to 3.13. Nothing needs an API key.

## License

MIT
