# semantic-cache

People ask the same thing in different words: "how do I reset my password", "forgot my password, what now?", "password reset steps". An app that sends each of those to an LLM pays for the same answer three times and makes the user wait three times. semantic-cache sits in front of the model, recognises questions that mean the same thing, and answers them from a cache.

The hard part isn't the cache, it's knowing when two questions really are the same. "How do I cancel my order" and "how do I cancel my subscription" look alike and need different answers. Serving the wrong cached answer is worse than paying for a new one. So the goal is a cache that measures itself: hit rate, how often a hit was the wrong answer, and how much latency and money it saved, on real labelled data.

## Status

Just started. What exists so far:

- **An exact-match cache** that ignores case, spacing and trailing punctuation. It's the baseline: anything the semantic version adds has to beat it.
- **A wrapper** (`CachedLLM`) that answers from the cache when it can and keeps count of hits, tokens and provider time saved.
- **A provider interface** with one `complete()` method, and a fake LLM so everything runs without an API key.
- **Embedders and a vector store**: a default embedder that needs no model download, and an in-memory store with cosine search, kept separate per request context.

- **A semantic cache** (`SemanticCache`) that serves a cached answer when a cached question in the same context is similar enough, above a threshold. Answers can expire (`ttl_seconds`), and the least recently used are dropped past `max_entries`.
- **`explain`**, which says what the cache would do with a request and why: which cached questions it compared, their scores, and whether they had expired. It changes nothing.

The default threshold (0.85) is a cautious guess, not a measured value. The labelled dataset and the measurements that should replace it come next.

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

## Semantic lookup

```python
from semantic_cache import CachedLLM, SemanticCache
from semantic_cache.providers.fake import FakeLLM

llm = CachedLLM(FakeLLM(), SemanticCache(threshold=0.85, ttl_seconds=3600))
llm.ask("How do I reset my password?")
answer = llm.ask("how do I reset my password now")
answer.hit, answer.matched, round(answer.similarity, 2)
# (True, 'How do I reset my password?', 0.93)
```

A lookup tries an exact match first, since that's free and always right. Otherwise it takes the nearest cached question in the same context and serves its answer if the similarity is at least the threshold. Expired answers are skipped, so a stale answer isn't served through a similar question either.

To see why something hit or missed, ask the cache rather than guessing. The `semantic-cache` command does the same for a file of questions, one per line:

```console
$ semantic-cache explain "How do I cancel my subscription?" --known questions.txt
miss: the closest cached question scores 0.780, below the threshold 0.85
  0.780  'How do I cancel my order?', cached 0s ago
  0.555  'How do I reset my password?', cached 0s ago
  0.000  'What are your opening hours?', cached 0s ago

$ semantic-cache explain "how do i reset my pasword" --known questions.txt -k 2
miss: the closest cached question scores 0.828, below the threshold 0.85
  0.828  'How do I reset my password?', cached 0s ago
  0.571  'How do I cancel my order?', cached 0s ago
```

Those two misses pull in opposite directions. The first is right: a different question that looks alike. The second is a typo of a cached question, and the cache should have served it. Lowering the threshold to 0.8 fixes the typo and still keeps the subscription question out, but only just. That's two examples, not evidence. The threshold should come from measuring false hits and missed hits on labelled pairs, which is the next step. From Python, it's `llm.explain(request)`.

## Embeddings

To find questions that mean the same thing, each question becomes a vector, and similar questions should get vectors pointing the same way. The default `HashingEmbedder` hashes words, word pairs and pieces of words into a 4,096-number vector. It needs no model download, no training and no network, and the same text gives the same vector in any process, so a saved cache keeps working.

It's a weak notion of meaning, and these real scores show where it breaks:

| question | compared with | similarity |
|---|---|---|
| How do I reset my password? | how do i reset my pasword | 0.83 |
| How do I reset my password? | password reset steps | 0.44 |
| How do I reset my password? | forgot my password, what now? | 0.38 |
| How do I reset my password? | What's the weather in Berlin? | 0.00 |
| How do I cancel my order? | How do I cancel my subscription? | **0.78** |

Typos and rewordings that share words score well. But the last row is the trap this project is about: two questions that differ in one word, need different answers, and score higher than real rewordings. No threshold separates those cases cleanly, so the plan is to measure on labelled pairs instead of guessing, and to let a real embedding model plug in through the same interface:

```python
from semantic_cache.embedders import register_embedder


@register_embedder("my-model")
class MyEmbedder:
    name = "my-model"
    dim = 384

    def embed(self, texts):  # one L2-normalised row per text
        ...
```

Vectors go in an `InMemoryStore`, which searches with one matrix product. That's simple and fast enough for tens of thousands of cached questions. Each request context (model, settings, system prompt) gets its own namespace, so a search can't return an answer given under a different system prompt.

## Development

```bash
pip install -e ".[dev]"
pre-commit install     # optional
pytest
```

CI runs ruff, mypy (strict) and the tests on Python 3.10 to 3.13. Nothing needs an API key.

## License

MIT
