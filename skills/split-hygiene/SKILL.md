---
name: split-hygiene
description: Use before any fit, walkforward or sweep — decides the purge width, embargo and window count so the validation split cannot leak. Also use when a validation score looks too good.
version: 1.0.0
requires:
  tools: [bars, fit, walkforward, sweep, artifact]
  asset_classes: [equity, crypto]
gates:
  - "the split spec (windows, purge, embargo) is written into the run manifest"
  - "purge >= label horizon + longest feature lookback, in bars"
  - "the OOS folds are non-overlapping, and this is asserted, not assumed"
artifacts: [split_spec, oos_curve]
scope: quant
---

# split hygiene

Every validation decision in this harness reduces to three dials. Set them deliberately; a default
you did not choose is the most common source of a fake result.

## The three dials

| Dial | Rule | Why |
|---|---|---|
| **purge** | ≥ label horizon + longest feature lookback, counted in bars | a sample whose label spans `h` bars is contaminated by any training sample within `h` of it |
| **embargo** | ≥ longest feature lookback, applied after the test block | a feature computed over the last `k` bars of train still overlaps the first test bars |
| **window count** | ≥ 5 folds, each ≥ 20 × horizon bars | fewer folds means the dispersion estimate is itself unreliable |

## Decide from the strategy, not from the tool defaults

1. **Is the label overlapping?** A 5-day forward return sampled daily overlaps by 4 days. Overlapping →
   purge = horizon. Non-overlapping (next-bar return, next-bar direction) → purge = 0 is defensible,
   but the embargo still equals the feature lookback.
2. **What is the longest lookback?** Take the maximum across features, not the average. A 252-day
   z-score means a 252-bar embargo when it feeds a linear model.
3. **Walkforward or k-fold?** Use walkforward whenever the strategy has state that persists across
   bars (positions, trailing stops, drawdown-based sizing). k-fold assumes exchangeability that
   intraday and multi-day strategies do not have.
4. **How many folds fit?** `n_bars / (20 × horizon)`. If that is below 5, do not invent more folds —
   widen the date range or shorten the horizon, and say which.
5. **Stitch or average?** Stitching OOS returns gives one curve but hides regime breaks; averaging
   fold metrics hides variance. Report both, and label which one the headline number came from.

## Procedure

1. Read the label definition and every feature's lookback from the strategy source. Do not guess.
2. Compute `purge = horizon + max(lookback)`, `embargo = max(lookback)`.
3. Choose the split kind from step 3 above; record the reason in one line.
4. Build the folds, then assert: no train index within `purge` bars of any test index; no overlapping
   test blocks.
5. Run. Then compare to the same run with `purge = 0` — a large drop is the size of the leak you
   would otherwise have shipped.
6. Write the spec and both numbers into the run.

## Gates

- The split spec is in the manifest, not in the transcript.
- The purge/embargo assertion runs as a test, and fails the run rather than warning.
- Sanitisers (scalers, imputers, target encoders) are fitted inside each fold. A scaler fitted on the
  full sample is leakage regardless of how the split is drawn.

## Pitfalls

- **Purging only the training side.** Test blocks overlap each other when windows step by less than
  the block length.
- **Centred rolling windows.** `rolling(window, center=True)` reads the future by construction.
- **Regime stitching.** Concatenating OOS returns across folds creates a synthetic path with seams;
  report per-fold metrics next to the stitched curve.
- **Fold-count theatre.** Ten 30-bar folds on a 300-bar sample is ten coin flips, not ten estimates.

## Stop

If `n_bars < 2 × (horizon + max_lookback)`, there is no valid split. Refuse, and state the sample
length the question would need.
