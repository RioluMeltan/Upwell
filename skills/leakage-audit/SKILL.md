---
name: leakage-audit
description: Use before reporting any positive result, and whenever a metric improves after a change that should not affect it — runs the probe set that finds look-ahead, survivorship and alignment leaks.
version: 1.0.0
requires:
  tools: [bars, backtest, artifact, exec]
  asset_classes: [equity, crypto]
gates:
  - "every probe in this skill has a recorded pass or fail"
  - "a failing probe blocks the result from being reported as positive"
  - "the future-shift probe is run on every strategy, not only on suspicious ones"
artifacts: [probe_table, leak_findings]
scope: quant
---

# leakage audit

Seven probes. Each one is cheap; each one has caught a real result. Run all seven before a positive
number reaches the user, and record pass or fail for each — an unrun probe is a fail.

## The probe set

| # | Probe | Pass looks like | What a fail means |
|---|---|---|---|
| 1 | **Future shift** — shift every feature back one bar and re-run | performance collapses to noise | the model was reading the label's own bar |
| 2 | **Purge to zero** — re-run with `purge = 0` | performance drops materially | the split, not the signal, was carrying it |
| 3 | **Shuffled label** — permute `y` within folds | IC/AUC ≈ 0 | the pipeline leaks through the fold boundary, not through the feature |
| 4 | **Univariate vs joint** — score each feature alone, then all together | joint is a modest improvement | a jump from 0.02 to 0.30 single-to-joint is a leak, not synergy |
| 5 | **Survivorship** — add delisted instruments to `universe` | performance changes little | the result only exists among companies that survived |
| 6 | **Alignment** — re-derive the signal timestamp from the bar's close time | identical to the original | the signal was formed with data published after it |
| 7 | **Cost monotonicity** — sweep 0 → 20 bps | monotonically worse | a cost model that improves returns is miscalibrated or double-counting |

## Interpreting a near-leak

The hard case is not a probe that collapses; it is one that barely moves.

- A small improvement that survives every probe is a small edge. Report it as small, with its t-stat.
- A small improvement that disappears under probe 2 or 6 was the split or the clock. That is a leak
  that happened to be worth little — fix it anyway, because the next strategy will reuse the code.
- If two probes fail in different directions (say 1 and 5), stop and read the data pipeline. That
  pattern is usually an identifier joined to the wrong side of a panel.

## Procedure

1. Freeze the result you are auditing: run id, artifact ids, parameter set. Do not re-tune mid-audit.
2. Run probes 1, 2, 6 — these need no re-fit and catch most leaks.
3. Run 3 and 4 — these need a re-fit on a fresh model id.
4. Run 5 and 7 — these need alternative data or cost inputs.
5. Write `probe_table` and attach it to the run. Quote it next to the result, not after it.
6. If any probe fails: report the defect, not the return.

## Pitfalls

- **Probing the strategy but not the data loader.** A loader that fills a missing bar with the last
  price can fabricate a zero-return period that looks like low volatility.
- **Probing on the tuned parameters.** Probes must run on the configuration that produced the number.
- **Treating a passing probe set as proof.** It bounds a class of errors; it does not establish an
  edge. Sample size and multiple testing remain.

## Stop

If you cannot run probes 1, 2 and 6 — for example because the data loader cannot reproduce a
timestamp — do not report the result at all. Say which probe was impossible and why.
