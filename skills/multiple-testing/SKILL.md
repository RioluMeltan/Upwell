---
name: multiple-testing
description: Use when more than one variant of a strategy was tried, or when a sweep produced a leaderboard — decides what counts as a trial and what n_trials to report.
version: 1.0.0
requires:
  tools: [backtest, sweep, artifact]
  asset_classes: [equity, crypto]
gates:
  - "n_trials is reported next to every performance number a selection produced"
  - "the deflated Sharpe uses the reported n_trials, not 1"
  - "the search history that produced n_trials is in the run manifest"
artifacts: [trial_ledger, deflated_metrics]
scope: quant
---

# multiple testing

The number that decides whether a result means anything is not the Sharpe. It is **how many things
you tried before this one looked good**, and nobody but you knows that number.

## What counts as a trial

Count every configuration whose result you saw and could have acted on. That is the whole rule; the
cases below are its edge, not an exception list.

| Case | Counts? | Why |
|---|---|---|
| A parameter set you backtested | yes | you saw the number |
| A variant you abandoned after one run | yes | you saw the number first |
| A bug fix that changed returns | yes | it produced a different result you then kept |
| Re-running an identical configuration | no | same result, no new information |
| Changing only the random seed | no, if you report seed variance separately | otherwise yes |
| A cost assumption change you kept | yes | it changed the number you reported |
| A strategy from a paper, tested once, unmodified | no | you brought no selection |

If you cannot produce the ledger, that is the finding: the result is unreportable as an edge.

## Procedure

1. Before the first run, write down the hypothesis and what would falsify it. This is the only
   record that will be honest, because it exists before the answer does.
2. Keep a `trial_ledger` artifact: every configuration, every result, in order, append-only.
   The harness records it; do not reconstruct it from memory.
3. Derive `n_trials` from the ledger using the table above, and write the rule you applied.
4. Report `n_trials`, the raw metric, the deflated metric and the probability the observed Sharpe
   could arise from noise at that search size.
5. If `n_trials` is large and the deflated figure is not distinguishable from zero, say so plainly:
   the search found nothing, and that is a result.

## How to read the output

- The deflated number is the one to quote. The raw number is a description of the best draw.
- A leaderboard is a selection device. The top row of a 240-trial sweep is the maximum of 240 draws,
  so its expected value under no signal is positive by construction.
- Prefer reporting the whole distribution of trials to the single best row. It shows the shape of the
  search — flat means noise, isolated spike means one lucky corner.

## Pitfalls

- **The `n_trials = 1` lie.** It is the most common dishonest number in the field, and it is almost
  always a bug rather than an intent: the sweep tool counted folds, not variants.
- **Counting only the official trials.** Exploration you did in `exec` counts. So does a variant you
  reasoned yourself out of after seeing its equity curve.
- **Deflating a metric whose distribution is not the one assumed.** Overlapping multi-day returns are
  autocorrelated, which inflates the effective sample and therefore the Sharpe. Report the assumed
  sample size.
- **Re-selecting after a negative result.** Every restart is a new trial. The ledger makes this
  visible instead of convenient.

## Stop

If a search produced many variants and the trial ledger is unavailable, do not report an edge. Report
the strategy as untested and the ledger as the blocker.
