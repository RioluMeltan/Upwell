---
name: consequential-decision
description: Use when a decision is hard to reverse or commits capital — convenes the bull/bear panel, which may only argue from cited artifacts and is allowed to conclude there is no case.
version: 1.0.0
requires:
  tools: [debate, memory, artifact, metrics]
  asset_classes: [equity, crypto]
  extras: [data]
gates:
  - "every standing argument cites an artifact id, an assumption and a falsifier"
  - "both sides wrote a steel-man of the other side"
  - "the verdict is a structured decision with a pivot, not a summary"
  - "the outcome is written to memory as a claim or a negative_result"
artifacts: [panel_arguments, disagreement_map, verdict]
scope: quant
---

# Consequential decision

**Decision it produces:** whether to act on something qualitative and consequential, under what
conditions, and what would reverse the call.

Use it when the question is not answerable by one more backtest: whether a strategy deserves
capital, whether a regime assumption is safe, whether a data source is good enough to build on,
whether two claims in the register contradict each other.

## Gates

- [ ] Every standing argument has `evidence` (artifact ids), `assumptions`, and a `falsifier`.
- [ ] Each side wrote a steel-man of the other side, cited. No steel-man, no opening round.
- [ ] The verdict is `proceed | proceed_with_conditions | stop | insufficient_evidence |
      one_side_vacant`, with `settled`, `contested`, `unresolved` and a `pivot`.
- [ ] The outcome is in memory: a claim (preregistered, not supported) or a negative result with
      a cause of death.

## Steps

1. **Frame the question as a decision, not a topic.** Tool: `debate` (frame step). "Should this
   trade at 0.25x for one quarter" beats "is momentum good". Write the pivot you expect, so the
   panel can surprise you.
2. **Convene.** Tool: `debate`. Same evidence pool and tool budget for both sides. Round 1
   opening plus steel-man; round 2 rebut-or-concede; round 3 optional.
3. **Drop the uncited.** Anything without an artifact id is not an argument; the schema rejects
   it before the judge sees it. Do not rescue a good-sounding point by finding evidence for it
   after the fact — that is the model arguing with itself.
4. **Read the map, not the score.** Settled points are true for both sides. Contested points name
   the evidence conflict. Unresolved points are the honest unknowns; report them.
5. **Record.** Tool: `memory`. A go-decision creates a `preregistered` claim with a review date.
   A stop creates a `negative_result` whose cause of death is copied from the winning argument.
   A two-sided null creates a `negative_result` with cause `no_edge` and the search queries.

## The honesty clause

This skill exists because persona debates always find something. Three prohibitions:

- **`no_case_made` is a valid answer** and must be recorded with the queries that produced it.
  "I looked in four places and found nothing" is a finding.
- **The judge may not manufacture balance.** If one side has standing evidence and the other has
  none, the verdict is `one_side_vacant` — carrying the name of the empty side, not a symmetric
  score.
- **A verdict is not a result.** The panel justifies spending compute; only a gated run under the
  standard gates turns a claim into `supported`.

## How this is usually faked

- **Two personas, no slots.** Bull and bear prose with nowhere to put evidence, so fluency
  decides. If the output has no evidence ids, it is entertainment.
- **Balanced by construction.** "On the other hand…" appended to make it look fair. Manufactured
  balance is the failure mode, not the courtesy.
- **A judge that synthesises.** The moment the judge writes new sentences it becomes a third
  unaudited opinion. Its output is a scorecard, not an essay.
- **Never writing it down.** A debate that leaves no claim and no gravestone is a conversation,
  and it will be repeated next month.

## Output

`panel_arguments` — the standing set per side, with evidence, assumptions, falsifiers.
`disagreement_map` — settled · contested · unresolved.
`verdict` — action, conditions, confidence, pivot, review date.
