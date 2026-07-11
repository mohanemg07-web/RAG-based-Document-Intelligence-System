# Citation accuracy — metric definition & grading rubric

**Metric.** *Citation accuracy* = the fraction of evaluated questions for which
**every** citation attached to the answer is *supported* — i.e. the cited source
chunk actually contains the information the answer attributes to it.

Formally, for a set of questions Q, let a question be **citation-correct** iff:
1. the answer contains ≥1 citation, **and**
2. for every citation *c* on that answer, the cited chunk's text entails the
   specific claim the answer draws from *c* (no hallucinated or mis-attributed
   citations).

```
citation_accuracy = (# citation-correct questions) / (# questions with an answer)
```

Questions where the model correctly abstains ("not in the documents") and makes
no factual claim are excluded from the denominator.

## LLM grader rubric

The grader (Cohere command-r, temperature 0) receives the question, the answer,
and the full text of every cited chunk, and returns strict JSON:

```json
{"all_citations_supported": true|false, "unsupported": [<marker>...], "reason": "..."}
```

Grade **each** citation with this standard:

- **Supported** — the cited chunk states, or unambiguously entails, the claim the
  answer attributes to that citation. Paraphrase is fine; the *fact* must be present.
- **Unsupported** — the claim is absent from the cited chunk, contradicts it, or
  the citation is attached to a claim it has no bearing on (mis-attribution).

A question is citation-correct **only if `all_citations_supported` is true**.

## Honesty notes

- This metric is computed by an LLM grader; the rubric and per-question grader
  outputs are saved to `eval/results/citation_<timestamp>.json` for audit.
- Requires `COHERE_API_KEY`. Until it is run, the README reports this metric as
  **pending** — never a placeholder number.
