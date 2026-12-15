---
name: compiled-kernels
description: Use when a measured bottleneck in Python is eating a run — escalate numpy → numba → Rust/PyO3 in that order, and prove the compiled path reproduces the Python reference exactly.
version: 1.0.0
requires:
  tools: [exec, artifact, metrics]
  asset_classes: [equity, crypto]
  extras: [data]
gates:
  - "a measured bottleneck exists, with the timing recorded as an artifact"
  - "the lowest rung that fixes it is used (numpy, then numba, then Rust, then C++)"
  - "the compiled kernel reproduces the Python reference within a stated tolerance, asserted in a test"
  - "the run manifest records which kernel path executed and the build hash"
artifacts: [bench, parity_report, kernel_build]
scope: quant
---

# Compiled kernels

**Decision it produces:** whether a hot path deserves a compiled implementation, and on which
rung of the ladder — plus the proof that compiling it changed speed and not numbers.

The point is throughput. A ten-million-row feature build in a second instead of a minute makes a
sweep possible. It does **not** make the harness low-latency: the broker round-trip still measures
in milliseconds (docs/14). If someone wants this skill for latency, the answer is the
`research-feasibility` skill.

## Gates

- [ ] A bottleneck measured with a timing artifact. "It feels slow" is not a bottleneck.
- [ ] The lowest rung that clears it: **numpy → numba → Rust/PyO3 → C++**. Every rung must be
      justified against the one below.
- [ ] Parity: the compiled kernel matches a pure-Python reference within a stated tolerance, with
      a test that runs in CI on the plain install (skipped if the extra is absent).
- [ ] Provenance: `kernels/<name>/build.json` records compiler version, flags, source hash, and
      the artifact id of the parity report.

## Steps

1. **Measure.** Tool: `exec`. Time the current path with `time.perf_counter` over a realistic
   workload, and write the timing as an artifact. Record the machine — a speedup on someone else's
   laptop is not evidence.
2. **Vectorise.** Rewrite the hot loop as array operations. Free, portable, no new dependency, and
   it usually wins outright.
3. **numba.** `@njit` over the same Python. Same language, no ABI, no build step, no packaging
   problem. If this clears the budget, stop — do not write Rust for fun.
4. **Rust via PyO3/maturin.** Only now. Layout: `kernels/<name>/{Cargo.toml,src/lib.rs}`, exposed
   as an optional extra (`upwell[kernels]`), built with `maturin develop` through `exec(lang=shell)`.
   Keep the boundary coarse: one call per block of work, not per element — the boundary costs
   ~1–2 µs and that is the only exchange rate that matters.
5. **C++** only when a dependency forces it: an exchange SDK, a vendor parser, a licensed library.
   Wrapping someone else's C++ is fine; writing new C++ here is a maintenance decision, not a
   performance one.
6. **Prove parity.** Tool: `exec`. Same inputs through both paths, compare with a stated tolerance
   (exact for integer/logic paths; `rtol=1e-12` for float sums, and never `fast-math`). Divergence
   beyond tolerance fails the test, not the review.

## The rule that protects the project

**Compiling must not create a second implementation of a metric.** One Sharpe, one drawdown, one
cost formula — that is a project principle. So:

- A kernel may accelerate a *computation*; it may not redefine a *definition*.
- If the kernel and `upwell.quant` disagree, the kernel is wrong, regardless of how much faster it
  is. `upwell.quant` is the reference, always.
- Any run that used a compiled path records it, so a result can be attributed to an implementation
  and not just to a version.

## Determinism rules for native code

- No threads inside a kernel unless the reduction order is fixed (otherwise float sums differ run
  to run, and the artifact hash moves).
- No `fast-math`, no `unsafe` FP contraction that changes results.
- All RNG seeded from the run's seed, not from a native default.
- Panics map to a typed error, never to a process abort that loses the run.
- SIMD-dependent code paths must be selected by a recorded flag, and the parity test runs both.

## How this is usually faked

- **Benchmarking the wrong thing.** Timing a 10k-row sample when the real run is 10M, or timing
  while a sweep competes for the same cores.
- **Escalating two rungs at once.** Writing Rust because it is interesting, then discovering numba
  would have done the job in an afternoon.
- **Parity by inspection.** Two implementations that "look the same" and differ at the 4th decimal
  because of an accumulation order.
- **Selling latency.** Quoting kernel microseconds while the round-trip to the venue is 12ms.

## Output

`bench` — measured before/after, on this machine.
`parity_report` — tolerance, test result, artifact id.
`kernel_build` — compiler, flags, source hash, extra name.
