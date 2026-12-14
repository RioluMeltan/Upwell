"""Fetch the licensed corpus, split it into citation-carrying chunks.

No model, no embeddings, no prose written by us â€” this script only downloads text that is free to
redistribute, extracts it, and cuts it on heading boundaries. See rag/SOURCES.md for the licence
audit and rag/citations.jsonl for sources that may be cited but never indexed.

    uv run python scripts/ingest_corpus.py --limit 40          # smoke
    uv run python scripts/ingest_corpus.py                    # full source set
    uv run python scripts/ingest_corpus.py --source sklearn   # one source

Output: rag/corpus/chunks.jsonl, one JSON object per chunk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

from typing import Any

from upwell._optional import require

ROOT = Path.cwd()
CORPUS = ROOT / "rag" / "corpus"
RAW = CORPUS / "raw"


def configure(root: str | Path = ".") -> None:
    global ROOT, CORPUS, RAW
    ROOT = Path(root).resolve()
    CORPUS = ROOT / "rag" / "corpus"
    RAW = CORPUS / "raw"

TARGET_WORDS = 450  # ~600 tokens at 1.33 tokens/word
OVERLAP = 0.15

UA = "upwell-corpus-builder/0.1 (research harness; contact: upwell@example.com)"


@dataclass
class Source:
    key: str
    base: str
    licence: str
    version: str
    kind: str  # "sphinx" | "html"
    select: str = ""  # regex over Sphinx docnames
    urls: tuple[str, ...] = ()
    cap: int = 200
    tokens_per_chunk: int = TARGET_WORDS


SOURCES: dict[str, Source] = {
    "statsmodels": Source(
        key="statsmodels",
        base="https://www.statsmodels.org/stable/",
        licence="BSD-3-Clause",
        version="0.15.x",
        kind="sphinx",
        select=r"^(generated/statsmodels\.(regression|tsa\.(arima|stattools|seasonal|holtwinters)"
        r"|discrete\.discrete_model|stats\.(stattools|diagnostic)|graphics\.)"
        r"|(regression|tsa|stats|diagnostic|discretemod|glm|mixed_linear|example_formulas"
        r"|endog_exog|pitfalls|contrasts|duration|rlm|vector_ar|anova|optimization)$)",
        cap=180,
    ),
    "sklearn": Source(
        key="sklearn",
        base="https://scikit-learn.org/stable/",
        licence="BSD-3-Clause",
        version="stable",
        kind="sphinx",
        select=r"^(modules/(model_selection|calibration|cross_validation|metrics|preprocessing"
        r"|grid_search|common_pitfalls|feature_selection|model_evaluation)"
        r"|modules/generated/sklearn\.(model_selection|metrics|calibration|preprocessing"
        r"|feature_selection|cross_decomposition)\.[A-Za-z])",
        cap=260,
    ),
    "nist": Source(
        key="nist",
        base="https://www.itl.nist.gov/div898/handbook/",
        licence="US Government work, public domain",
        version="e-Handbook, 2012 revision",
        kind="html",
        urls=(
            "pmc/pmc.htm",
            "pmc/section1/pmc11.htm",
            "pmc/section2/pmc21.htm",
            "pmc/section3/pmc31.htm",
            "pmc/section4/pmc41.htm",
            "pmc/section5/pmc51.htm",
            "ppc/ppc.htm",
            "ppc/section1/ppc11.htm",
            "ppc/section2/ppc21.htm",
            "ppc/section3/ppc31.htm",
            "ppc/section4/ppc41.htm",
            "pmd/pmd.htm",
            "pmd/section1/pmd11.htm",
            "pmd/section4/pmd44.htm",
            "eda/eda.htm",
            "eda/section3/eda35.htm",
            "eda/section3/eda36.htm",
            "pri/pri.htm",
            "pri/section1/pri11.htm",
            "pri/section5/pri59.htm",
            "rmp/rmp.htm",
            "rmd/rmd.htm",
            "sec1/section2/sec12.htm",
        ),
        cap=40,
    ),
    "sec": Source(
        key="sec",
        base="https://www.sec.gov/",
        licence="US Government work, public domain",
        version="EDGAR, current",
        kind="html",
        urls=(
            "search-filings/edgar-search-assistance/accessing-edgar-data",
            "search-filings/edgar-search-assistance",
        ),
        cap=20,
    ),
}


# â”€â”€ extraction â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

BLOCK_TAGS = {"h1", "h2", "h3", "h4", "p", "li", "dt", "dd", "pre", "table", "caption"}
SKIP_TAGS = {"script", "style", "nav", "header", "footer", "aside"}


class Blocks(HTMLParser):
    """Pull heading and paragraph text out of a documentation page, drop chrome."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, str]] = []
        self._skip = 0
        self._tag = ""
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip += 1
        elif tag in BLOCK_TAGS and not self._skip:
            self._flush()
            self._tag = tag

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self._skip:
            self._skip -= 1
        elif tag in BLOCK_TAGS and self._tag == tag:
            self._flush()

    def handle_data(self, data):
        if not self._skip and self._tag:
            self._buf.append(data)

    def _flush(self):
        text = re.sub(r"\s+", " ", " ".join(self._buf)).strip()
        if text and len(text) > 1:
            self.blocks.append((self._tag, text))
        self._buf, self._tag = [], ""

    def close(self):
        super().close()
        self._flush()


RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")


def rst_sections(text: str) -> list[tuple[str, str]]:
    """Split reStructuredText on its heading underlines. Returns (heading_path, body)."""
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    stack: list[str] = []
    body: list[str] = []

    def flush():
        chunk = "\n".join(body).strip()
        if chunk:
            sections.append((" â€º ".join(stack) or "(top)", chunk))
        body.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and RST_UNDERLINE.match(nxt) and len(line.strip()) <= len(nxt.strip()) + 2:
            level = "=-~^\"'`#*+".index(nxt.strip()[0])
            flush()
            del stack[level:]
            stack.append(line.strip())
            i += 2
            continue
        if not line.startswith(("   ", "\t")) and line.strip().startswith(".. "):
            i += 1  # drop Sphinx directives
            continue
        body.append(line)
        i += 1
    flush()
    return sections


def html_sections(html: str) -> list[tuple[str, str]]:
    parser = Blocks()
    parser.feed(html)
    parser.close()
    sections: list[tuple[str, str]] = []
    stack: list[str] = []
    body: list[str] = []

    def flush():
        chunk = "\n\n".join(body).strip()
        if chunk:
            sections.append((" â€º ".join(stack) or "(top)", chunk))
        body.clear()

    for tag, text in parser.blocks:
        if tag in {"h1", "h2", "h3", "h4"}:
            flush()
            level = int(tag[1])
            del stack[level - 1 :]
            stack.append(text.strip().rstrip("#").strip())
        else:
            body.append(text)
    flush()
    return sections


# â”€â”€ chunking â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def split_body(body: str, target: int) -> list[str]:
    """Split a section body into ~target-word pieces on paragraph boundaries, with overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if not paras:
        return []
    # a single paragraph can still be enormous (API pages with no sub-headings): hard-split it
    flat: list[str] = []
    for para in paras:
        words = para.split()
        if len(words) <= target:
            flat.append(para)
        else:
            for i in range(0, len(words), target):
                flat.append(" ".join(words[i : i + target]))
    paras = flat
    out: list[str] = []
    cur: list[str] = []
    words = 0
    for para in paras:
        n = len(para.split())
        if words + n > target and cur:
            out.append("\n\n".join(cur))
            keep = max(1, int(len(cur) * OVERLAP))
            cur, words = cur[-keep:], sum(len(p.split()) for p in cur[-keep:])
        cur.append(para)
        words += n
    if cur:
        out.append("\n\n".join(cur))
    return out


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_chunks(source: Source, url: str, sections: list[tuple[str, str]]) -> list[dict]:
    chunks: list[dict] = []
    for heading, body in sections:
        for piece in split_body(body, source.tokens_per_chunk):
            if len(piece.split()) < 12:  # drop nav crumbs and stubs
                continue
            header = f"[{source.key}/{source.version} Â· {heading}]"
            text = f"{header}\n{piece}"
            chunks.append(
                {
                    "id": sha(text)[:16],
                    "source": source.key,
                    "licence": source.licence,
                    "version": source.version,
                    "url": url,
                    "section": heading,
                    "text": text,
                    "words": len(piece.split()),
                    "tokens": int(len(piece.split()) * 1.33),
                    "sha256": sha(text),
                }
            )
    return chunks


# â”€â”€ fetching â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def fetch(client: Any, url: str, dest: Path) -> str | None:
    if dest.exists():
        return dest.read_text(encoding="utf-8", errors="replace")
    for attempt in range(3):
        try:
            r = client.get(url, headers={"User-Agent": UA}, timeout=30.0, follow_redirects=True)
            if r.status_code == 200:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(r.text, encoding="utf-8")
                return r.text
            if r.status_code == 404:
                return None
            time.sleep(0.6 * (attempt + 1))
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return None


def sphinx_docnames(client: Any, source: Source, limit: int) -> list[str]:
    dest = RAW / source.key / "_searchindex.js"
    raw = fetch(client, urljoin(source.base, "searchindex.js"), dest)
    if not raw:
        return []
    blob = raw[raw.find("{") : raw.rfind("}") + 1]
    try:
        index = json.loads(blob)
    except json.JSONDecodeError:
        return []
    pattern = re.compile(source.select)
    names = [d for d in index.get("docnames", []) if pattern.match(d)]
    return sorted(names)[: min(limit, source.cap)]


def ingest(source: Source, limit: int) -> list[dict]:
    chunks: list[dict] = []
    httpx = require("httpx", extra="data")
    with httpx.Client(http2=False) as client:
        if source.kind == "sphinx":
            names = sphinx_docnames(client, source, limit)
            print(f"  {source.key}: {len(names)} docnames matched")
            jobs: list[tuple[str, str, str]] = [(name, "", "") for name in names]
        else:
            jobs = [(urljoin(source.base, u), u, "html") for u in source.urls[:limit]]

        def work(job):
            url, rel, kind = job
            if source.kind == "sphinx":
                name = url
                # autodoc pages live in generated/ â€” their RST is a list of method names, not prose.
                if "generated/" not in name:
                    dest = RAW / source.key / f"{name.replace('/', '__')}.rst.txt"
                    raw = fetch(client, urljoin(source.base, f"_sources/{name}.rst.txt"), dest)
                    if raw is not None:
                        url = urljoin(source.base, f"{name}.html")
                        chunks = make_chunks(source, url, rst_sections(raw))
                        if sum(c["words"] for c in chunks) >= 150:
                            return chunks
                dest = RAW / source.key / f"{name.replace('/', '__')}.html"
                html = fetch(client, urljoin(source.base, f"{name}.html"), dest)
                url = urljoin(source.base, f"{name}.html")
                return make_chunks(source, url, html_sections(html)) if html else []
            dest = RAW / source.key / rel.replace("/", "__")
            html = fetch(client, url, dest)
            return make_chunks(source, url, html_sections(html)) if html else []

        with ThreadPoolExecutor(max_workers=6) as pool:
            for result in pool.map(work, jobs):
                chunks.extend(result)

    # parallel jobs fetch both .rst and .html for the same page; keep the richer one
    seen: dict[str, dict] = {}
    for c in chunks:
        key = sha(c["text"])[:16]
        seen.setdefault(key, c)
    return sorted(seen.values(), key=lambda c: (c["source"], c["section"], c["id"]))


def ingest_corpus(
    root: str | Path = ".",
    *,
    sources: list[str] | None = None,
    limit: int = 200,
    out=print,
) -> list[dict]:
    configure(root)
    chosen = list(sources) if sources else list(SOURCES)
    CORPUS.mkdir(parents=True, exist_ok=True)
    out_path = CORPUS / "chunks.jsonl"
    all_chunks: list[dict] = []
    for key in chosen:
        out(f"[{key}] {SOURCES[key].licence}")
        got = ingest(SOURCES[key], limit)
        out(f"  -> {len(got)} chunks, {sum(c['tokens'] for c in got):,} tokens")
        all_chunks.extend(got)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for chunk in all_chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    by_source: dict[str, int] = {}
    for chunk in all_chunks:
        by_source[chunk["source"]] = by_source.get(chunk["source"], 0) + 1
    out(f"\ntotal {len(all_chunks):,} chunks -> {out_path.relative_to(ROOT)}")
    for key, value in sorted(by_source.items()):
        out(f"  {key:14s} {value:6,}")
    return all_chunks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project root; corpus goes in <root>/rag")
    ap.add_argument("--source", action="append", choices=sorted(SOURCES), help="repeatable")
    ap.add_argument("--limit", type=int, default=200, help="max documents per source")
    args = ap.parse_args(argv)
    ingest_corpus(args.root, sources=args.source, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())

