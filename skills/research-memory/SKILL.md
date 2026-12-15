---
name: research-memory
description: Use when starting new research on a strategy, or when a run concludes — recall prior claims before testing one again, then record the verdict or the death.
version: 1.0.0
requires:
  tools: [memory, backtest, metrics, artifact]
  asset_classes: [equity, crypto]
  extras: [data]
gates:
  - "recall ran before the first new claim, or a 'no prior art' result is recorded"
  - "the claim names its evidence artifacts and the gate that decided it"
  - "every abandoned idea is written as a negative_result with a cause of death and a revisit_if"
artifacts: [recall_digest, preregistration, claim, negative_result]
scope: quant
---

# Research memory

**Decision it produces:** whether to start this line of research at all, and how the result is
to be remembered so the next session does not repeat it.

An agent without memory re-tests the same dead idea every week and calls it progress. This skill
is how a run becomes knowledge: check the register first, pre-register what you are about to
claim, then record the verdict — including when the verdict is "this is dead".

## Gates

- [ ] `memory(recall)` ran on the hypothesis before any new run, and its result is quoted
      (including "no prior art", which is itself information).
- [ ] The claim carries `evidence` artifact ids and a `verdict_basis` naming the gate or metric
      that decided it.
- [ ] Every killed idea exists as a `negative_result` with a cause of death and `revisit_if`.

## Steps

1. **Recall before you compute.** Tool: `memory`. Query the hypothesis, not the ticker
   ("cross-sectional momentum crypto 20d", not "BTC"). Read the digest: what was tried, what
   died, what is decaying. If a matching claim is `falsified`, stop and report it with the
   evidence — that is a successful run of the skill, not a blocked one.
2. **Pre-register.** Tool: `memory(remember, kind=prereg)`. Write the hypothesis, the parameter
   grid, and the acceptance threshold **before** running. Hash it. Anything you explore outside
   the grid is exploratory and cannot become a claim without fresh data.
3. **Run.** Tool: `backtest` or `sweep`. Normal skills apply — costs, red-team, null models.
4. **Adjudicate.** Tool: `memory(adjudicate)`. Status is one of `supported`, `falsified`,
   `expired`, `inconclusive`, with the basis named. `inconclusive` is a real answer; do not
   promote a weak result to `supported` because the session is ending.
5. **Record the death, not just the win.** If the result is negative, write a
   `negative_result` (see below). If positive, write the claim with its decay check date.

## Negative results are the output too

Most of research is negative, and it is the part every tool throws away. Three rules:

- **Cause of death, not a paragraph.** `lookahead | cost | overfit | regime | sample |
  data_quality | no_edge | capacity`. The count is the insight: six of nine dying of `cost` means
  stop assuming cheap fills.
- **Minimal reproduction.** The record carries `upwell repro <run_id>` so the death can be
  re-verified in one command.
- **`revisit_if`, not "never".** A negative result is a verdict under stated conditions. Name the
  condition that would revive it (fees below 1bps, 4h bars, a new venue), because that is what
  makes the graveyard a queue rather than a wall.

## How this is usually faked

- **Memory as a chat log.** A transcript is not a register: no status, no evidence, no count.
  If it cannot be queried for "what is falsified", it is not memory.
- **Claims without evidence.** A number in the memory that no artifact backs is worse than
  nothing — it gets trusted later.
- **Silent re-tests.** Running the same idea under a new name, because nobody checked first.
  This is the failure the blocking recall rule exists to catch.
- **Keeping only the winner.** Deleting the failures makes the surviving claim look inevitable
  and hides that nine attempts preceded it — which is exactly the multiple-testing problem the
  harness is meant to price.

## Output

`recall_digest` — prior art, quoted, with artifact ids.
`preregistration` — the hashed hypothesis and grid.
`claim` or `negative_result` — status, basis, evidence, and the next check or the revival
condition.
