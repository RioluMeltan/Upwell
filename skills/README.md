# skills/

Procedures the agent loads on match - not knowledge, not tools. Each skill is a
decision procedure with falsifiable gates; read `_template/SKILL.md` before
adding one.

```
skills/
  README.md                 this index
  _template/SKILL.md        copy this; the checklist at the bottom is the review gate
  split-hygiene/            shipped
  leakage-audit/            shipped
  multiple-testing/         shipped
  text-signal-lag/          shipped
  research-memory/          shipped
  consequential-decision/   shipped
  research-feasibility/     shipped
  compiled-kernels/         shipped
```

## Install

Bundled skills are installed on demand into the project skills directory
(`.upwell/skills/`) or the user-wide directory (`~/.config/upwell/skills/`):

```bash
upwell install skills                                  # all bundled skills into this project
upwell install skills --user                           # all bundled skills for this user
upwell install skills split-hygiene leakage-audit     # only named skills
upwell install skills --force                          # replace existing copies
```

From a source checkout the repository `skills/` directory is also discovered
directly. Run `upwell skills check` to validate installed skills and their
requirements.

## Status

| Skill | Needs | Status |
|---|---|---|
| `split-hygiene` | `fit`, `walkforward`, `sweep` | ready |
| `leakage-audit` | `backtest`, `exec` | ready |
| `multiple-testing` | `sweep`, `backtest` | ready |
| `text-signal-lag` | `news`, `filings`, `sentiment`, `bars` | ready |
| `research-memory` | `memory`, `backtest` | ready |
| `consequential-decision` | `debate`, `memory` | ready |
| `research-feasibility` | `limits`, `bars`, `memory` | ready |
| `compiled-kernels` | `upwell bench` (optional Rust kernel) | ready |

Planned, not yet bundled: `vol-targeting-and-sizing`,
`cross-sectional-momentum`, `time-series-momentum`, `factor-construction`,
`portfolio-construction`, `factor-mining`.

`cost-sensitivity` is not a skill - it is a cost sweep over `backtest`. `purged-cv` became
`split-hygiene`.

All eight skills are version `1.0.0` and pass `upwell skills check`. Each loaded
skill body is SHA-256 hashed in the run manifest alongside its gates, so a run
that skipped a gate is visibly incomplete.

## Hard rules for anything in this folder

1. No numbers. Procedures here, values from runs.
2. One procedure per skill.
3. Decision first, gates second, steps third.
4. `requires` must match what the body uses; the loader enforces it.
5. At most 120 lines of body.
6. Skills never change config, add tools, or read keys.
