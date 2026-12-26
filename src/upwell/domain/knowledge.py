"""Cited retrieval over the licence-gated corpus (hashing + BM25 hybrid).

Reads the corpus the ingest script produced under ``rag/``. If the index has not
been built, a hashing index is built in memory. Citable-only sources are
returned as references and never contribute text.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from upwell._optional import require
from upwell.domain.core.errors import ConfigError

DIM = 4096
TOKEN = re.compile(r"[a-z0-9_]{2,}")
MAX_TEXT_CHARS = 500


def _features(text: str) -> list[str]:
    words = TOKEN.findall(text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]


def _bucket(token: str) -> int:
    digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
    return int.from_bytes(digest[:4], "little") % DIM


def _hashing_vector(text: str, idf: Any, dim: int) -> Any:
    numpy = require("numpy", extra="data")
    vec = numpy.zeros(dim, dtype=numpy.float32)
    accum: dict[int, float] = {}
    for token in _features(text):
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        accum[bucket] = accum.get(bucket, 0.0) + (1.0 if digest[4] & 1 else -1.0)
    for index, total in accum.items():
        vec[index] = numpy.sign(total) * (1.0 + numpy.log(abs(total) + 1.0)) * idf[index]
    norm = numpy.linalg.norm(vec)
    return vec / norm if norm else vec


def _build_hashing(chunks: list[dict[str, Any]]) -> tuple[Any, Any]:
    numpy = require("numpy", extra="data")
    df = numpy.zeros(DIM, dtype=numpy.float32)
    for chunk in chunks:
        for bucket in {_bucket(token) for token in _features(chunk["text"])}:
            df[bucket] += 1
    idf = numpy.log((1 + len(chunks)) / (1 + df)).astype(numpy.float32)
    matrix = numpy.vstack([_hashing_vector(chunk["text"], idf, DIM) for chunk in chunks])
    return matrix.astype(numpy.float32), idf


def _load_chunks(rag_root: Path) -> list[dict[str, Any]]:
    path = rag_root / "corpus" / "chunks.jsonl"
    if not path.exists():
        raise ConfigError(f"no RAG corpus at {path}; run `python scripts/ingest_corpus.py` first")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_citations(rag_root: Path) -> list[dict[str, Any]]:
    path = rag_root / "citations.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_index(rag_root: Path, chunks: list[dict[str, Any]]) -> tuple[Any, Any, str]:
    numpy = require("numpy", extra="data")
    index = rag_root / "index"
    meta_path = index / "meta.json"
    vectors_path = index / "vectors.f32"
    idf_path = index / "idf.npy"
    if meta_path.exists() and vectors_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("backend") == "hashing" and meta.get("n") == len(chunks) and idf_path.exists():
            matrix = numpy.frombuffer(vectors_path.read_bytes(), dtype="<f4").reshape(
                meta["n"], meta["dim"]
            )
            return matrix, numpy.load(idf_path), "hashing"
    matrix, idf = _build_hashing(chunks)
    return matrix, idf, "hashing-memory"


def _bm25(chunks: list[dict[str, Any]], text: str) -> Any:
    numpy = require("numpy", extra="data")
    docs = [TOKEN.findall(chunk["text"].lower()) for chunk in chunks]
    avgdl = sum(len(doc) for doc in docs) / max(1, len(docs))
    df: dict[str, int] = {}
    for doc in docs:
        for term in set(doc):
            df[term] = df.get(term, 0) + 1
    n = len(docs)
    scores = numpy.zeros(n, dtype=numpy.float32)
    for term in TOKEN.findall(text.lower()):
        if term not in df:
            continue
        idf = numpy.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
        for index, doc in enumerate(docs):
            tf = doc.count(term)
            if tf:
                scores[index] += (
                    idf * tf * (1.5 + 1) / (tf + 1.5 * (1 - 0.75 + 0.75 * len(doc) / avgdl))
                )
    return scores


def _normalise(values: Any) -> Any:
    numpy = require("numpy", extra="data")
    low, high = float(values.min()), float(values.max())
    if high <= low:
        return numpy.zeros_like(values)
    return (values - low) / (high - low)


def _matches(chunk: dict[str, Any], filters: Mapping[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, wanted in filters.items():
        value = chunk.get(key)
        if isinstance(value, str) and isinstance(wanted, str):
            if wanted.lower() not in value.lower():
                return False
        elif value != wanted:
            return False
    return True


def _blocked_sources(citations: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Ids and sources whose licence forbids indexing a body at retrieval time."""
    blocked_ids: set[str] = set()
    blocked_sources: set[str] = set()
    for row in citations:
        if row.get("text_indexed") is not False and row.get("text_indexed") is not None:
            continue
        if row.get("text_indexed") is None and row.get("indexed") is True:
            continue
        for key in ("id", "doc_id", "source"):
            value = row.get(key)
            if value:
                token = str(value).lower()
                blocked_ids.add(token)
                blocked_sources.add(token)
    return blocked_ids, blocked_sources


def _licence_allowed(
    chunk: dict[str, Any],
    blocked_ids: set[str],
    blocked_sources: set[str],
) -> bool:
    if chunk.get("text_indexed") is False:
        return False
    source = str(chunk.get("source") or "").lower()
    if source in blocked_sources:
        return False
    for key in ("id", "doc_id", "source"):
        value = chunk.get(key)
        if value and str(value).lower() in blocked_ids:
            return False
    return True


def retrieve(
    query: str,
    *,
    rag_root: str | Path = "rag",
    k: int = 6,
    filters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    require("numpy", extra="data")
    root = Path(rag_root)
    citations = _load_citations(root)
    blocked_ids, blocked_sources = _blocked_sources(citations)
    chunks = [
        chunk
        for chunk in _load_chunks(root)
        if _licence_allowed(chunk, blocked_ids, blocked_sources)
    ]
    if not chunks:
        raise ConfigError(
            "RAG corpus has no chunks; run `upwell install corpus --essential` before querying"
        )
    k = max(1, min(int(k), 10))
    matrix, idf, backend = _load_index(root, chunks)
    query_vec = _hashing_vector(query, idf, matrix.shape[1])
    dense = matrix @ query_vec
    lexical = _bm25(chunks, query)
    scores = 0.5 * _normalise(dense) + 0.5 * _normalise(lexical)

    eligible = [i for i, chunk in enumerate(chunks) if _matches(chunk, filters)]
    order = sorted(eligible, key=lambda i: float(scores[i]), reverse=True)[:k]
    results = []
    for rank, index in enumerate(order, start=1):
        chunk = chunks[index]
        results.append(
            {
                "rank": rank,
                "id": chunk["id"],
                "source": chunk.get("source"),
                "section": chunk.get("section"),
                "citation": f"[{chunk.get('source')} §{chunk.get('section')}]",
                "url": chunk.get("url"),
                "licence": chunk.get("licence"),
                "score": round(float(scores[index]), 6),
                "text": str(chunk["text"])[:MAX_TEXT_CHARS],
            }
        )

    query_terms = set(TOKEN.findall(query.lower()))
    citable = []
    for row in citations:
        if row.get("text_indexed") is not False:
            continue
        blob = f"{row.get('title', '')} {row.get('why', '')}".lower()
        if any(term in blob for term in query_terms):
            citable.append(
                {
                    "id": row.get("id"),
                    "title": row.get("title"),
                    "url": row.get("url"),
                    "licence": row.get("licence"),
                    "why": row.get("why"),
                    "text_indexed": False,
                }
            )
    return {
        "query": query,
        "k": k,
        "results": results,
        "citable_only": citable[:5],
        "corpus": {"chunks": len(chunks), "backend": backend},
    }
