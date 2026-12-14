# Corpus — licence audit and build

Only text that is free to redistribute is indexed. Everything else is citable: the agent may name a
source and tell the user to read it, but never holds its text and never paraphrases it.
`citations.jsonl` is that list, and `text_indexed: false` is enforced at retrieval.

## Indexed

| Source | Licence | Basis | Selection | ~Chunks |
|---|---|---|---|---|
| statsmodels docs | BSD-3-Clause | project licence covers docs | `generated/statsmodels.*` for regression, tsa, discrete, stats, graphics | — |
| scikit-learn user guide | BSD-3-Clause | project licence covers docs | `modules/*` for model_selection, calibration, cross_validation, metrics, preprocessing, feature_selection, common_pitfalls | — |
| NIST/SEMATECH e-Handbook | US Government work | 17 U.S.C. §105 — NIST employee works are not subject to copyright in the US | hand-listed sections: process control, process monitoring, model validation, EDA | — |
| SEC EDGAR | US Government work | 17 U.S.C. §105 | EDGAR access documentation | — |

Chunk counts are printed by the build and stored in `rag/index/meta.json`; they are not written here
because a hand-maintained number is a number that goes stale.

## Citable, never indexed

| Source | Why not indexed |
|---|---|
| FRED / ALFRED methodology pages | FRED's terms state series content may be owned by third parties; the docs pages mix Fed and third-party material |
| Open Source Asset Pricing signal metadata | construction code is GPL-2.0; no separate licence published for the data |
| QuantEcon lectures | CC BY-SA — share-alike, and whether chunking is a derivative is not a question worth litigating |
| SSRN / NBER / journal PDFs | all rights reserved |
| Broker and exchange API docs | copyrighted, and versioned weekly — encoded as tool schemas instead |
| Wikipedia / Investopedia | CC BY-SA and all rights reserved |

## Build

```bash
uv run python scripts/ingest_corpus.py                  # fetch + chunk → rag/corpus/chunks.jsonl
uv run python scripts/ingest_corpus.py --limit 20       # smoke
uv run python scripts/ingest_corpus.py --source nist    # one source

uv run python scripts/embed_corpus.py                   # vectorise (hashing, offline, no install)
uv run python scripts/embed_corpus.py --backend fastembed   # semantic; needs: uv add --optional rag fastembed
uv run python scripts/embed_corpus.py --query "robust standard errors" -k 5
```

Raw downloads are cached under `rag/corpus/raw/`, so a re-run after a chunking change costs no network.

## Two backends, one contract

| Backend | Dim | Deps | Good at | Weak at |
|---|---|---|---|---|
| `hashing` (default) | 512 | numpy | API-reference lookup, exact terms, acronyms | paraphrase, "how do I…" questions |
| `fastembed` | 384 | +fastembed (ONNX, CPU) | paraphrase and intent | exact identifiers |

`rag/index/meta.json` records the backend, dimension and the hash of the chunk file it was built
from, so a stale index is detectable rather than silent. Rebuild whenever the chunker changes.

## Rules the chunker enforces

- One heading path per chunk, prefixed into the text: `[statsmodels/0.15.x › OLS › Notes]`.
- 450 words per chunk with 15% paragraph overlap; nothing under 12 words survives (nav crumbs, stubs).
- Prose comes from Sphinx `_sources/*.rst.txt` when it has body text, HTML otherwise — API pages are
  autodoc stubs in RST, so the fallback is the normal path for them.
