# skills/

Procedures the agent loads on match — not knowledge, not tools. Read `docs/10-skills.md` before
adding one.

```
skills/
  README.md                 this index
  _template/SKILL.md        copy this; the checklist at the bottom is the review gate
  split-hygiene/            shipped
  leakage-audit/            shipped
  multiple-testing/         shipped
  text-signal-lag/          shipped
  research-memory/          shipped text, runtime pending phase 4 (no `memory` tool yet)
  consequential-decision/   shipped text, runtime pending phase 4 (no `debate` tool yet)
  research-feasibility/     shipped
  compiled-kernels/         shipped
```

## Status

| Skill | Needs | Status |
|---|---|---|
| `split-hygiene` | `fit`, `walkforward`, `sweep` | text complete |
| `leakage-audit` | `backtest`, `exec` | text complete |
| `multiple-testing` | `sweep`, `backtest` | text complete |
| `text-signal-lag` | `news`, `sentiment`, `bars` | text complete |
| `research-memory` | `memory` tool (phase 4) | text complete, tool pending |
| `consequential-decision` | `debate` tool (phase 4) | text complete, tool pending |
| `research-feasibility` | `limits` | text complete |
| `compiled-kernels` | `upwell bench` | text complete |

Six more are planned in `docs/10-skills.md` §Bundled inventory: `vol-targeting-and-sizing`,
`cross-sectional-momentum`, `time-series-momentum`, `factor-construction`, `portfolio-construction`
and `factor-mining`.

`cost-sensitivity` is not a skill — it is `backtest(cost_sweep=True)`. `purged-cv` became
`split-hygiene`.

Nothing becomes `1.0.0` until `upwell skills check` passes and the body hash is recorded in
`skills/index.json`. The loader is built (phase 4.5); `upwell skills check` is green on all eight.

## Hard rules for anything in this folder

1. No numbers. Procedures here, values from runs.
2. One procedure per skill.
3. Decision first, gates second, steps third.
4. `requires` must match what the body uses; the loader enforces it.
5. ≤120 lines of body.
6. Skills never change config, add tools, or read keys.
