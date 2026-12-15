"""Golden RAG probes, hybrid retrieval, k cap and the text_indexed licence gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from upwell.domain import knowledge
from upwell.domain.knowledge import retrieve

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "rag" / "queries" / "golden.jsonl"


def _golden_probes() -> list[dict[str, Any]]:
    if not GOLDEN.exists():
        pytest.skip(f"golden probes not present at {GOLDEN}")
    return [
        json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def _golden_fixture(tmp_path: Path) -> Path:
    probes = _golden_probes()
    by_topic: dict[str, list[str]] = {}
    for probe in probes:
        by_topic.setdefault(str(probe["expected_topic"]), []).append(str(probe["q"]))
    chunks: list[dict[str, Any]] = []
    for topic, queries in sorted(by_topic.items()):
        text = " ".join(queries) + (
            f" {topic.replace('-', ' ')} reference notes and textbook explanation."
        )
        chunks.append(
            {
                "id": f"chunk-{topic}",
                "source": topic,
                "licence": "CC0",
                "section": f"{topic} guide",
                "url": f"https://example.test/{topic}",
                "topic": topic,
                "text": text,
            }
        )
    chunks.append(
        {
            "id": "chunk-distractor",
            "source": "distractor",
            "licence": "CC0",
            "section": "unrelated",
            "url": "https://example.test/unrelated",
            "topic": "unrelated",
            "text": "gardening notes about soil acidity, rainfall and tomato varieties",
        }
    )
    # A deliberately leaked row from a citable-only source must be blocked at
    # retrieval, even if a broken corpus build wrote its body into chunks.
    chunks.append(
        {
            "id": "chunk-leaked-fred",
            "source": "fred-legal",
            "licence": "mixed: Fed-authored and third-party owned series",
            "section": "leaked terms",
            "url": "https://fred.example/legal",
            "topic": "leaked",
            "text": "SECRET BODY deflated sharpe newey west robust standard errors",
        }
    )
    root = tmp_path / "rag"
    _write_jsonl(root / "corpus" / "chunks.jsonl", chunks)
    _write_jsonl(
        root / "citations.jsonl",
        [
            {
                "id": "fred-legal",
                "title": "FRED / ALFRED Legal Notices and Terms of Use",
                "url": "https://fred.example/legal",
                "why": "series ownership and redistribution limits for robust standard errors",
                "licence": "mixed",
                "text_indexed": False,
                "text": "SECRET BODY should never be served as a citation body",
            }
        ],
    )
    return root


def test_golden_probe_file_is_valid_and_must_cite() -> None:
    probes = _golden_probes()
    assert len(probes) >= 5
    for probe in probes:
        assert str(probe["q"]).strip()
        assert str(probe["expected_topic"]).strip()
        assert probe["must_cite"] is True
    topics = {probe["expected_topic"] for probe in probes}
    assert {"cross-validation", "multiple-testing", "costs"}.issubset(topics)


def test_golden_probes_hit_recall_at_six_on_the_fixture(tmp_path: Path) -> None:
    root = _golden_fixture(tmp_path)
    probes = _golden_probes()
    hits = 0
    for probe in probes:
        result = retrieve(str(probe["q"]), rag_root=root, k=6)
        assert result["k"] == 6
        assert len(result["results"]) <= 6
        for row in result["results"]:
            assert row["citation"].startswith("[") and "§" in row["citation"]
            assert row["text"]
        sources = {row["source"] for row in result["results"]}
        if probe["expected_topic"] in sources:
            hits += 1
    recall = hits / len(probes)
    assert recall == pytest.approx(1.0)


def test_hybrid_retrieval_uses_both_bm25_and_dense(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _golden_fixture(tmp_path)
    calls = {"bm25": 0, "dense": 0}
    original_bm25 = knowledge._bm25
    original_vector = knowledge._hashing_vector

    def bm25(*args: Any, **kwargs: Any) -> Any:
        calls["bm25"] += 1
        return original_bm25(*args, **kwargs)

    def vector(*args: Any, **kwargs: Any) -> Any:
        calls["dense"] += 1
        return original_vector(*args, **kwargs)

    monkeypatch.setattr(knowledge, "_bm25", bm25)
    monkeypatch.setattr(knowledge, "_hashing_vector", vector)
    result = retrieve("newey west standard errors autocorrelated returns", rag_root=root, k=3)
    assert calls["bm25"] == 1
    assert calls["dense"] >= 1
    assert result["results"][0]["source"] == "statistics"


def test_k_defaults_to_six_and_is_capped_at_ten(tmp_path: Path) -> None:
    root = _golden_fixture(tmp_path)
    default = retrieve("deflated sharpe ratio multiple testing", rag_root=root)
    assert default["k"] == 6
    capped = retrieve("standard errors", rag_root=root, k=50)
    assert capped["k"] == 10
    assert len(capped["results"]) <= 10
    floor = retrieve("standard errors", rag_root=root, k=0)
    assert floor["k"] == 1
    assert len(floor["results"]) == 1


def test_text_indexed_false_citations_never_return_a_body(tmp_path: Path) -> None:
    root = _golden_fixture(tmp_path)
    result = retrieve("fred legal terms robust standard errors", rag_root=root, k=10)
    assert all(row["source"] != "fred-legal" for row in result["results"])
    assert all("SECRET BODY" not in row["text"] for row in result["results"])
    # One chunk per unique golden topic + distractor; the leaked chunk is removed.
    expected_chunks = len({probe["expected_topic"] for probe in _golden_probes()}) + 1
    assert result["corpus"]["chunks"] == expected_chunks

    assert result["citable_only"], "the unindexed citation should still be citable"
    for row in result["citable_only"]:
        assert row["text_indexed"] is False
        assert "text" not in row
        assert "SECRET BODY" not in json.dumps(row)
