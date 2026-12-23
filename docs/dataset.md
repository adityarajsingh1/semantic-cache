# The labelled question pairs

[datasets/pairs.jsonl](../datasets/pairs.jsonl) is a set of question pairs, each labelled by hand with one thing: **would a cached answer to the first question be a correct answer to the second?** It's what the cache is measured against. A threshold, an embedder or a new matching rule is only better if it gets more of these right.

I wrote the first 147, in four domains: customer support, everyday questions, programming and travel. More from other people would help most, because one person's questions all sound alike, and because the pairs that matter are the ones I didn't think of.

## The format

One JSON object per line:

```json
{"id": "support-003", "a": "How do I cancel my order?", "b": "How do I cancel my subscription?", "same": false, "kind": "near-miss", "domain": "support"}
{"id": "travel-009", "a": "Can I bring a power bank in checked luggage?", "b": "Can I bring a power bank in hand luggage?", "same": false, "kind": "near-miss", "domain": "travel", "note": "usually not in checked, yes in hand luggage"}
```

- `id` is the domain, a dash and a three-digit number. Use the next free number for the domain.
- `a` and `b` are the two questions, written the way people really type them: lower case, missing question marks, typos and all, where that's realistic.
- `same` is the label: `true` if one answer serves both.
- `kind` is what makes the pair interesting (below). It has to agree with `same`.
- `domain` groups pairs, so results can be reported per domain. Use an existing one if it fits, or a new single lower-case word.
- `note` is optional. Use it when the label was a close call, so a reviewer can see your reasoning.

## Choosing the label

Ask whether you'd be happy to be given the first question's answer when you asked the second. Not whether they're about the same thing.

- "How do I cancel my order?" / "I want to cancel an order I placed yesterday": **same**. The answer is the same steps.
- "How do I cancel my order?" / "How do I cancel my subscription?": **different**, however similar they look.
- "What's the capital of Australia?" / "What's the largest city in Australia?": **different**. Canberra is the right answer to one and the wrong answer to the other.

When the answer depends on something neither question says (the asker's passport, their specific booking), label it as if a sensible general answer were cached, and add a note.

Some questions should never be cached, whatever they're paired with: the current time, today's weather, anything about one person's account. They can go in the dataset as `related` pairs with a note, but they're really a cache-safety question, not a matching one.

## Choosing the kind

| kind | same answer? | what it is | example |
|---|---|---|---|
| `paraphrase` | yes | the same question in different words | "how do I tie a tie" / "how to tie a necktie" |
| `typo` | yes | the same question, misspelt or mangled | "refund policy" / "whats ur refund polcy" |
| `near-miss` | no | looks alike, but one detail changes the answer: an entity, a number, a negation, a direction, a time | "turn on 2FA" / "turn off 2FA" |
| `related` | no | the same topic, a different question | "how do I clean a cast iron pan" / "how do I season one" |
| `unrelated` | no | nothing in common | a handful, as a sanity check |

Near-misses are the most valuable. They're the pairs where a cache serves a wrong answer, which is worse than serving no answer. If you add only one kind, add those. Unrelated pairs are easy for any embedder and make the numbers look better than they are, so please don't add many.

## Adding pairs

1. Add your lines to the end of `datasets/pairs.jsonl`.
2. Run `semantic-cache dataset`. It checks every line (fields, ids, a kind that agrees with the label, duplicates of pairs already there) and reports all problems at once, with line numbers.
3. Run `pytest`.
4. Open a pull request. Say where the questions came from. Don't paste real customers' questions with anything personal in them.
