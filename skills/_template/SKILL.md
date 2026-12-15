---
name: skill-name
description: Use when <the specific trigger, not the topic> — <the decision it produces>.
version: 0.1.0
requires:
  tools: []
  asset_classes: []
  extras: []
gates:
  - "<a check that either passes or doesn't>"
artifacts: []
scope: quant
---

# <Skill name>

**Decision it produces:** <one sentence. If it only produces more analysis, it is not a skill.>

## Gates

These must appear in the result. A run that skipped one is incomplete, not merely weaker.

- [ ] <gate 1>
- [ ] <gate 2>
- [ ] <gate 3>

## Steps

1. **<Step>.** Tool: `name`. Produces: `<artifact kind>`.
2. **<Step>.** Tool: `name`. Produces: `<artifact kind>`.
3. **<Step>.** Tool: `name`. Produces: `<artifact kind>`.

## How this is usually faked

- <the specific leakage or bias this method attracts>
- <the shortcut that looks like the method>

## Output

<The artifact ids the caller should expect. No numbers here, by rule.>

<!--
Review checklist — see docs/10 §Authoring and review checklist
[ ] description names a trigger
[ ] decision stated in the first line
[ ] every step names a tool and its artifact
[ ] requires matches the body
[ ] no numbers
[ ] pitfalls name the fake
[ ] body ≤ 120 lines
-->
