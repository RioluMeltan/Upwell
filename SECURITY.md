# Security policy

## Reporting a vulnerability

Use GitHub's private vulnerability reporting:
<https://github.com/RioluMeltan/Upwell/security/advisories/new>

Do not open a public issue for a security bug.

## In scope

- A key or credential written to `upwell.toml`, a run manifest, an artifact, a log or a transcript.
  Keys are meant to live only in the OS keyring or the environment.
- `exec` escaping its scratch directory, or reading or writing outside it.
- Path traversal through an artifact id, run id, or a data source name.
- A tool result bypassing the `Artifact` contract to return a raw object.

## Out of scope

- The profitability or risk of any strategy. A losing strategy is a research result.
- Look-ahead inside strategy code the user wrote. `DataView(as_of)` guards the data read; the
  `leakage_check` tool reports what it finds.
- Anything that requires the attacker to already control the user's machine, config file or
  environment.
- The optional `[kernels]` wheel and other third-party extras — report those upstream.

## Supported versions

The latest 1.0.x release on PyPI.
