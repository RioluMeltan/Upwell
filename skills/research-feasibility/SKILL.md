---
name: research-feasibility
description: Use before building any strategy whose edge might live below your data or execution resolution — computes required vs available resolution and refuses when the edge is invisible.
version: 1.0.0
requires:
  tools: [limits, bars, metrics, memory]
  asset_classes: [equity, crypto]
  extras: [data]
gates:
  - "required resolution is quantified (holding period, signal half-life, rebalance interval)"
  - "available resolution is cited from `upwell limits`, not assumed"
  - "the cost-implied resolution bound is computed from the CostModel and the intended turnover"
  - "the verdict (feasible | borderline | impossible) is recorded before any code is written"
artifacts: [resolution_audit]
scope: quant
---

# Research feasibility

**Decision it produces:** whether this question can be answered at all on this install — and if
not, the smallest change (coarser frequency, better data, lower turnover) that would make it
answerable.

The most expensive mistake in quantitative work is not a bad model. It is a fine model evaluated
at a resolution coarser than its edge, which produces a plausible number with no relationship to
what would happen live.

## Gates

- [ ] `required` is a number: min(holding period, signal half-life, rebalance interval), with the
      safety factor stated.
- [ ] `available` is cited from `upwell limits --json`, including data granularity and the
      execution round-trip.
- [ ] The **cost-implied resolution** is computed: at this turnover, which rebalancing frequency
      does the cost model already rule out?
- [ ] A verdict — `feasible | borderline | impossible` — is written to memory before implementation.

## Steps

1. **Read the limits.** Tool: `limits`. Do not assume; the numbers are per install and `upwell
   bench` measures them. If `data` cannot supply the frequency the strategy needs, stop here.
2. **Quantify the requirement.** Tool: `exec`. Holding period from the strategy, half-life from the
   signal's autocorrelation (estimate it, do not guess), rebalance interval from the design. Take
   the minimum and divide by a safety factor of at least 3.
3. **Compare.** If `required << available`, refuse and say why in one sentence with the citation.
   If they are within a factor of ~3, the answer will be a sensitivity study, not a proof — say
   that up front so nobody later mistakes it for evidence.
4. **Check the cost floor.** Tool: `metrics` + `CostModel`. Compute the cost-implied resolution:
   turnover × cost per trade versus the gross edge. For most retail strategies this binds before
   latency does, and it is the cheapest kill available.
5. **Record.** Tool: `memory`. `impossible` is a `negative_result` with cause `capacity` or
   `cost`, a `revisit_if` (better data, a coarser design, lower fees), and the audit artifact.

## The two honest refusals

- **"Not computable here."** The edge is below the resolution. Say the number: "signal half-life
  40s; available 60s bars; required 3× finer than available."
- **"Computable, but not tradeable."** The backtest is possible; the cost/latency path is not. Say
  which one fails, because they lead to different fixes.

## How this is usually faked

- **Assuming the data is good enough** because the vendor lists a frequency. Listed ≠ complete ≠
  point-in-time.
- **Ignoring the cost floor.** A 1-minute strategy with 10bps costs and 50% daily turnover is
  arithmetically dead; latency never gets a vote.
- **Proposing Rust for a latency problem.** Rust buys throughput. The round-trip to a retail broker
  is milliseconds; no compiled kernel changes that. Say so plainly instead of shipping a rewrite
  that cannot help.
- **Skipping the audit for "obvious" cases.** The obvious case is exactly where a resolution
  mistake goes unnoticed for a month.

## Output

`resolution_audit` — required, available, cost-implied bound, verdict, and the smallest change
that would make it feasible.
