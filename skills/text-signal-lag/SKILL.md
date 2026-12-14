---
name: text-signal-lag
description: Use for any news, filing or social feature — decides the publication lag per source and which clock the text aligns to, so the signal is point-in-time rather than retrospectively obvious.
version: 1.0.0
requires:
  tools: [news, filings, social, sentiment, bars, artifact]
  asset_classes: [equity, crypto]
  extras: [data, text]
gates:
  - "every text item carries published_at, and ingest time is recorded separately"
  - "the chosen lag is stated in bars, per source, with its basis"
  - "the result is reported with and without the lag, or the lag is justified from data"
artifacts: [lag_distribution, alignment_spec, both_results]
scope: quant
---

# text signal lag

Text has two timestamps and they are not the same: when it was published, and when you could have
seen it. Using the first as if it were the second is the most reliable way to produce a spectacular
backtest that cannot be traded.

## Lag by source type

| Source | Typical lag from event to availability | What to set |
|---|---|---|
| Exchange announcement, wire | seconds | still ≥ 1 bar: you cannot trade on the same bar's close you learned from |
| News aggregator | seconds to minutes, plus your polling | use your poll interval, not the publisher's timestamp |
| SEC filing | minutes after acceptance; acceptance time is later than the period end | align to **acceptance datetime**, never the period end or filing date alone |
| Social post | seconds, but discovery is delayed | measure your own discovery lag |
| Blog, research note | hours to days | treat as next-day at best |

## Procedure

1. For each source, record `published_at`, `first_seen_at` (your ingest time) and `retrieved_at`.
   Without the middle one you cannot compute a lag — you can only assume one.
2. Compute the lag distribution. Use its high percentile, not its median: the slow tail is what
   decides tradability.
3. Convert to bars and round **up**. A 4-hour lag on daily bars is 1 bar; on hourly bars it is 4.
4. Align the signal to the first bar whose close is strictly after `published_at + lag`. Assert it.
5. Run twice — lagged and unlagged — and report both. If lags do not change the answer, say so in
   one line and move on; if they do, the lagged number is the only one that is real.
6. Store `lag_distribution` and `alignment_spec` with the run.

## The unlagged result is not useless

It is a bound. `unlagged − lagged` estimates how much of the apparent edge was the speed of the
reader rather than the information in the text. A strategy whose entire edge is that gap is a
latency arbitrage claim, which is out of scope here and should be refused as such.

## Pitfalls

- **Filing date vs acceptance date.** A 10-K covers a period ending months earlier; using the period
  end imports the entire market reaction.
- **Timestamp timezone.** Aggregators publish in UTC, bars are in exchange time. Convert before
  joining, and assert the join produced no duplicate or dropped rows.
- **Republished and updated articles.** The same story reappears with a new timestamp; dedupe on
  content, keep the earliest `published_at` and the earliest `first_seen_at`.
- **Survivorship in the feed.** Articles that were deleted or corrected after the fact are usually
  missing from historical pulls, which makes the sample look cleaner than it was.

## Stop

If a source provides only a date and no time, treat every item as available at the close of the
following session, and say that this is an assumption rather than a measurement.
