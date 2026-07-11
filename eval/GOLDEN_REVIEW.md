# Golden set — manual review checklist

`python -m eval.generate_golden` generates a **20-question sample**, prints it, and
**pauses** for your approval before writing the full `golden_200.jsonl`. Use this
checklist on the sample. If more than ~2–3 of the 20 fail, answer **N** at the prompt,
adjust (re-seed with `--seed`, or edit the generation prompt in `generate_golden.py`),
and re-run. The golden set is what every RAGAS / citation number is measured against,
so garbage here silently corrupts every downstream metric.

Each printed item shows: `id`, source title + chunk id, the **Q**uestion, and the
**G**round **T**ruth.

## Check each question on four axes

### 1. Specificity — is the question precise?
- [ ] Has a **single, unambiguous** answer (not "tell me about X").
- [ ] **Self-contained** — no "according to the passage / this text / the above". A user
      must be able to ask it cold.
- [ ] Not trivially broad ("What is history?") nor a yes/no with no substance.

### 2. Answerability from the corpus — can retrieval actually find it?
- [ ] The answer is present in the **source chunk** (the one that generated it) and is
      the kind of fact that lives in the Wikipedia corpus we indexed.
- [ ] Not answerable **only** from outside knowledge / the question's own wording.
- [ ] Not dependent on a figure, table, or image that didn't survive text chunking.
- [ ] Reasonably distinctive terms so dense+BM25 can locate it (avoid questions whose
      keywords match thousands of chunks equally).

### 3. Ground-truth correctness — is GT right and tight?
- [ ] GT is **factually correct** per the source chunk (spot-check against `source_title`).
- [ ] GT is **concise and complete** — the actual answer, not a paraphrase of the question
      or an essay. Short is good (a name, date, phrase).
- [ ] GT does **not** leak the answer into the question, and isn't circular.
- [ ] No hallucinated specifics (numbers/dates not in the source).

### 4. No duplicates / no leakage across the set
- [ ] Not a near-duplicate of another sample question (same fact reworded).
- [ ] The 20 aren't all drawn from 2–3 articles — reasonable topic spread (they're
      sampled from distinct shuffled chunks, but eyeball it).

## Decision
- **Approve (y)** only if the sample is broadly clean (≈17+/20 pass all four).
- **Reject (N)** otherwise → nothing is written; re-run after adjusting.
- Manual edits: after the full file is written you may hand-edit `golden_200.jsonl`
  (one JSON object per line) — keep `id`, `question`, `ground_truth`, `source_*` fields.

> Honesty note: this review is *your* judgement on quality. RAGAS still scores the full
> pipeline objectively afterward; a clean golden set just means those scores mean something.
