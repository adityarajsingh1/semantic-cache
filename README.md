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

- **147 hand-labelled question pairs** saying whether one cached answer is right for both questions, a third of them near-misses that look alike but need different answers. `semantic-cache dataset` checks and counts them.

- **Measurements** on those pairs (`semantic-cache evaluate`): hits, false hits and precision at each threshold, and the best threshold under a false-hit limit.
- **A replay benchmark** (`semantic-cache replay`) that runs a traffic log through no cache, the exact cache and the semantic cache, and counts provider calls, wrong answers, cost and latency. Prices and provider latency are assumptions, and are labelled as such.

**The measurements say the built-in embedder shouldn't be used for semantic matching.** On my pairs it gives similar questions with different answers *higher* scores than real rewordings, so at every threshold it serves more wrong answers than right ones. The numbers are [below](#how-well-it-works). Until a real embedding model is plugged in, the exact cache is the safe choice. Testing a real model is the next thing I want to do: this environment can't download one.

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

Those two misses pull in opposite directions. The first is right: a different question that looks alike. The second is a typo of a cached question, and the cache should have served it. Lowering the threshold to 0.8 fixes the typo and still keeps the subscription question out, but only just. Measured on all the pairs, 0.8 turns out to be a bad idea: it serves a wrong answer for half of the different-answer pairs ([below](#how-well-it-works)). From Python, it's `llm.explain(request)`.

## The labelled pairs

A threshold can't be chosen by looking at two examples, so the cache needs data where the right answer is known. [datasets/pairs.jsonl](datasets/pairs.jsonl) has 147 question pairs I labelled by hand, each with one label: would a cached answer to the first question be a correct answer to the second?

```console
$ semantic-cache dataset
147 pairs: 81 with the same answer, 66 with different answers
```

| kind | answer | pairs | example |
|---|---|---|---|
| paraphrase | same | 74 | "How do I exit vim?" / "how to quit vim" |
| typo | same | 7 | "How do I contact customer support?" / "how do I contact custmer suport" |
| near-miss | different | 52 | "How do I undo the last git commit?" / "How do I undo the last git push?" |
| related | different | 10 | "Who wrote Pride and Prejudice?" / "When was Pride and Prejudice written?" |
| unrelated | different | 4 | a sanity check |

They're spread over four domains: customer support (39), everyday questions (39), programming (38) and travel (31). The near-misses are the point. They're where a cache gets it wrong, and they're written to look as alike as real ones do: Australia vs Austria, docker `ps` vs `ps -a`, a power bank in hand vs checked luggage.

147 pairs is small, and I wrote both sides of every pair, so my phrasing is all over it. [docs/dataset.md](docs/dataset.md) explains how to label a pair and add more. Near-misses from real traffic would make the measurements far more trustworthy than anything else would.

## How well it works

`semantic-cache evaluate` treats each labelled pair as a one-entry cache: the answer to the first question is cached, and the second is asked. At a threshold, serving the answer for a same-answer pair is a **hit**, and serving it for a different-answer pair is a **false hit**: a wrong answer sent to a user. These are rates over the 147 pairs, not over traffic.

```console
$ semantic-cache evaluate
147 labelled pairs, embedder: hashing
separation (chance a same pair outscores a different one): 0.14
```

| threshold | hits (same pairs served) | false hits (different pairs served) | precision |
|---|---|---|---|
| exact match | 0/81 (0%) | 0/66 (0%) | - |
| 0.50 | 23/81 (28%) | 58/66 (88%) | 28% |
| 0.60 | 10/81 (12%) | 53/66 (80%) | 16% |
| 0.70 | 6/81 (7%) | 46/66 (70%) | 12% |
| 0.80 | 4/81 (5%) | 34/66 (52%) | 11% |
| 0.85 (the default) | 2/81 (2%) | 19/66 (29%) | 10% |
| 0.90 | 0/81 (0%) | 2/66 (3%) | 0% |
| 0.95 | 0/81 (0%) | 0/66 (0%) | - |

At 0.85, by kind:

| kind | should be served? | served |
|---|---|---|
| paraphrase | yes | 0/74 (0%) |
| typo | yes | 2/7 (29%) |
| near-miss | no | 19/52 (37%) |
| related | no | 0/10 (0%) |
| unrelated | no | 0/4 (0%) |

What I take from it:

- **The hashing embedder is worse than useless here.** A separation of 0.14 means a random different-answer pair outscores a random same-answer pair about 86% of the time. Chance would be 50%. There's no threshold where it helps: wherever it serves anything, most of what it serves is wrong. Asked for at most 1% false hits, the best it can do is a threshold of 0.92, which serves nothing.
- **That's what a word-overlap embedder should do on this data.** The near-misses are written to share almost every word ("cancel my order" / "cancel my subscription"), and real paraphrases often share almost none ("how do I exit vim" / "how to quit vim"). Measuring word overlap rewards exactly the wrong pairs.
- **The exact cache serves nothing on these pairs**, because the dataset leaves out questions that are identical once normalized. On real traffic it would catch exact repeats, and it never serves a wrong answer.
- **What would fix it is a real embedding model**, which places questions by meaning rather than by words. I'd expect one to separate paraphrases from unrelated questions well, and to still struggle with some near-misses. But I haven't measured that, because this environment can't download models. `--embedder` takes any registered embedder, so running the same table for one is a single command.

Some caveats. 147 pairs is small, and I wrote both sides of every pair. The dataset is deliberately hard: real traffic has more easy repeats and fewer near-misses than this. So these numbers say which embedder to trust, not what hit rate a real deployment would get. That's what the replay benchmark is for.

## What it saves

The pairs say whether matching is right. The replay says what that's worth on a stream of requests. `semantic-cache replay` takes a JSONL log (`{"question": ..., "intent": ...}` per line, where requests with the same intent share an answer) and runs it through no cache, the exact cache and the semantic cache. Without a log, it makes one up from the labelled pairs. Questions the pairs say share an answer become one intent with several phrasings. Requests pick an intent with a Zipf-like popularity, so a few questions make up most of the traffic, and then a phrasing at random.

```console
$ semantic-cache replay
500 simulated requests (seed 0, skew 1) from the labelled pairs
assumed: $1/$4 per million input/output tokens, 300 tokens an answer, 800 ms a provider call
```

| cache | provider calls | hit rate | wrong answers | cost (assumed) | saving | median / p95 latency |
|---|---|---|---|---|---|---|
| no cache | 500 | 0% | 0 (0%) | $0.604 | 0% | 800 / 800 ms |
| exact | 132 | 74% | 0 (0%) | $0.160 | 74% | 0.01 / 800 ms |
| semantic 0.85 (hashing) | 125 | 75% | 30 (6%) | $0.151 | 75% | 0.02 / 801 ms |

The prices, the answer length and the 800 ms per call are made up (change them with `--input-price`, `--output-price`, `--answer-tokens` and `--provider-ms`). The lookup times are measured. So are the counts, but on made-up traffic.

What it shows:

- **Most of the saving is from exact repeats.** On this log the exact cache already avoids three calls in four, and a hit takes about 10 microseconds instead of a provider round trip.
- **The semantic cache saves 7 more calls and serves 30 wrong answers to get them.** That's one more point of saving, paid for with 6% of all requests getting another question's answer.
- **A wrong match doesn't fix itself.** The 30 wrong answers came from just 7 questions, and none of those 7 ever reached the model: the first time each was asked, it matched a look-alike, so its own answer was never cached, and every later ask got the look-alike's answer again. A TTL limits how long that goes on, but it's the main reason a false hit costs more than a miss.
- **The p95 latency is a provider call for every cache**, because more than 5% of requests miss. A cache cuts average latency, not the worst case.

These numbers depend on the made-up traffic: more requests or a steeper skew raise everyone's hit rate (2,000 requests give the exact cache 89%), and `--skew 0.5` lowers it to 62%. The comparison between the caches held up in every setting I tried. A real log, with `--log`, is the only way to get numbers for a real app.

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

Typos and rewordings that share words score well. But the last row is the trap this project is about: two questions that differ in one word, need different answers, and score higher than real rewordings. No threshold separates those cases, as the [measurements](#how-well-it-works) show. A real embedding model plugs in through the same interface:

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
