"""Vectorise the chunked corpus and answer queries against it.

Two backends, one contract:

  hashing    (default) feature hashing over word uni/bi-grams + IDF, 512 dims, numpy only.
             Deterministic, offline, no install. Good for API-reference lookups ("OLS summary
             attribute") and weak on paraphrase.
  fastembed  BAAI/bge-small-en-v1.5, 384 dims, ONNX on CPU. Semantic. Needs one extra:
                 uv add --optional rag fastembed

    uv run python scripts/embed_corpus.py                      # build (hashing)
    uv run python scripts/embed_corpus.py --backend fastembed  # build (semantic)
    uv run python scripts/embed_corpus.py --query "robust standard errors" -k 5

Output: rag/index/vectors.f32, rag/index/idf.npy, rag/index/meta.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
CHUNKS = ROOT / "rag" / "corpus" / "chunks.jsonl"
INDEX = ROOT / "rag" / "index"


def configure(root: str | Path = ".") -> None:
    global ROOT, CHUNKS, INDEX
    ROOT = Path(root).resolve()
    CHUNKS = ROOT / "rag" / "corpus" / "chunks.jsonl"
    INDEX = ROOT / "rag" / "index"

DIM = 4096
TOKEN = re.compile(r"[a-z0-9_]{2,}")


def load_chunks() -> list[dict]:
    if not CHUNKS.exists():
        sys.exit(f"no chunks at {CHUNKS} â€” run scripts/ingest_corpus.py first")
    with CHUNKS.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def features(text: str) -> list[str]:
    words = TOKEN.findall(text.lower())
    grams = list(words)
    grams += [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
    return grams


def _bucket(token: str) -> int:
    digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
    return int.from_bytes(digest[:4], "little") % DIM


def hashing_vector(text: str, idf: np.ndarray) -> np.ndarray:
    vec = np.zeros(DIM, dtype=np.float32)
    acc: dict[int, float] = {}
    for tok in features(text):
        digest = hashlib.blake2b(tok.encode(), digest_size=8).digest()
        h = int.from_bytes(digest[:4], "little") % DIM
        acc[h] = acc.get(h, 0.0) + (1.0 if digest[4] & 1 else -1.0)
    for idx, total in acc.items():
        vec[idx] = np.sign(total) * (1.0 + np.log(abs(total) + 1.0)) * idf[idx]
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def build_hashing(chunks: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    df = np.zeros(DIM, dtype=np.float32)
    for c in chunks:
        for idx in {_bucket(t) for t in features(c["text"])}:
            df[idx] += 1
    idf = np.log((1 + len(chunks)) / (1 + df)).astype(np.float32)
    mat = np.vstack([hashing_vector(c["text"], idf) for c in chunks]).astype(np.float32)
    return mat, idf


def build_fastembed(chunks: list[dict]) -> tuple[np.ndarray, None]:
    try:
        from fastembed import TextEmbedding
    except ImportError:
        sys.exit(
            "fastembed is not installed. Run:  uv add --optional rag fastembed\n"
            "or keep the offline default:  uv run python scripts/embed_corpus.py"
        )
    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    mat = np.vstack(
        [np.asarray(v, dtype=np.float32) for v in model.embed([c["text"] for c in chunks])]
    )
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.where(norms == 0, 1, norms)).astype(np.float32), None


def build(backend: str) -> dict:
    chunks = load_chunks()
    print(f"{len(chunks):,} chunks from {CHUNKS.relative_to(ROOT)}")
    if backend == "fastembed":
        mat, idf = build_fastembed(chunks)
    else:
        mat, idf = build_hashing(chunks)

    INDEX.mkdir(parents=True, exist_ok=True)
    (INDEX / "vectors.f32").write_bytes(mat.astype("<f4").tobytes())
    if idf is not None:
        np.save(INDEX / "idf.npy", idf)
    meta = {
        "backend": backend,
        "dim": int(mat.shape[1]),
        "n": int(mat.shape[0]),
        "dtype": "<f4",
        "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "chunks_sha256": hashlib.sha256(CHUNKS.read_bytes()).hexdigest(),
        "sources": sorted({c["source"] for c in chunks}),
    }
    (INDEX / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"index: {meta['n']:,} x {meta['dim']} {backend} -> {INDEX.relative_to(ROOT)}")
    return meta


def load_index() -> tuple[np.ndarray, dict]:
    meta = json.loads((INDEX / "meta.json").read_text(encoding="utf-8"))
    raw = (INDEX / "vectors.f32").read_bytes()
    mat = np.frombuffer(raw, dtype="<f4").reshape(meta["n"], meta["dim"])
    return mat, meta


def bm25_scores(chunks: list[dict], text: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Lexical scoring. API reference is asked about in exact terms â€” HAC, OLS, Newey-West â€”
    so half the ranking signal is term overlap, not embedding similarity."""
    docs = [TOKEN.findall(c["text"].lower()) for c in chunks]
    avgdl = sum(len(d) for d in docs) / max(1, len(docs))
    df: dict[str, int] = {}
    for d in docs:
        for term in set(d):
            df[term] = df.get(term, 0) + 1
    n = len(docs)
    scores = np.zeros(n, dtype=np.float32)
    for term in TOKEN.findall(text.lower()):
        if term not in df:
            continue
        idf = np.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
        for i, d in enumerate(docs):
            tf = d.count(term)
            if tf:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
    return scores


def normalise(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def query(text: str, k: int) -> None:
    chunks = load_chunks()
    mat, meta = load_index()
    if meta["backend"] == "fastembed":
        from fastembed import TextEmbedding

        q = np.asarray(
            next(iter(TextEmbedding(model_name="BAAI/bge-small-en-v1.5").embed([text]))),
            dtype=np.float32,
        )
        q /= np.linalg.norm(q) or 1
    else:
        q = hashing_vector(text, np.load(INDEX / "idf.npy"))
    dense = mat @ q
    scores = 0.5 * normalise(dense) + 0.5 * normalise(bm25_scores(chunks, text))
    for rank, i in enumerate(np.argsort(-scores)[:k], 1):
        c = chunks[i]
        print(f"\n{rank}. {scores[i]:.3f}  [{c['source']}] {c['section']}")
        print(f"   {c['url']}")
        print("   " + c["text"].split("\n", 1)[1][:220].replace("\n", " ") + "â€¦")


def build_index(
    root: str | Path = ".",
    *,
    backend: str = "hashing",
) -> dict:
    configure(root)
    return build(backend)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project root; index goes in <root>/rag")
    ap.add_argument("--backend", choices=["hashing", "fastembed"], default="hashing")
    ap.add_argument("--query")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args(argv)
    configure(args.root)
    if args.query:
        query(args.query, args.k)
    else:
        build(args.backend)
    return 0


if __name__ == "__main__":
    sys.exit(main())

