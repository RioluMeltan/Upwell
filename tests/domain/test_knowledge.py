"""Hybrid retrieval: cited results, filters, k cap, and the licence gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from upwell.domain.knowledge import retrieve

CHUNKS = [
    {
        "id": "c1",
        "source": "statsmodels",
        "licence": "BSD-3-Clause",
        "section": "OLS",
        "url": "https://statsmodels.org/ols",
        "text": "OLS results use robust standard errors HC3 when the errors are heteroskedastic.",
    },
    {
        "id": "c2",
        "source": "sklearn",
        "licence": "BSD-3-Clause",
        "section": "cross_validation",
        "url": "https://scikit-learn.org/cv",
        "text": "Purged cross validation removes observations overlapping the test window.",
    },
    {
        "id": "c3",
        "source": "nist",
        "licence": "US Government work",
        "section": "process",
        "url": "https://nist.gov/eda",
        "text": "Control charts separate common cause variation from special cause signals.",
    },
]


@pytest.fixture()
def rag(tmp_path):
    root = tmp_path / "rag"
    (root / "corpus").mkdir(parents=True)
    (root / "corpus" / "chunks.jsonl").write_text(
        "\n".join(json.dumps(chunk) for chunk in CHUNKS) + "\n", encoding="utf-8"
    )
    (root / "citations.jsonl").write_text(
        json.dumps(
            {
                "id": "fred",
                "title": "FRED legal terms",
                "url": "https://fred.example/legal",
                "why": "redistribution of robust standard errors data",
                "licence": "mixed",
                "text_indexed": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return root


def test_relevant_chunk_comes_back_with_a_citation(rag) -> None:
    result = retrieve("robust standard errors OLS", rag_root=rag, k=2)
    top = result["results"][0]
    assert top["id"] == "c1"
    assert top["citation"] == "[statsmodels §OLS]"
    assert top["url"]
    assert result["corpus"]["backend"] == "hashing-memory"


def test_k_is_capped_at_ten(rag) -> None:
    assert retrieve("standard errors", rag_root=rag, k=50)["k"] == 10


def test_filters_narrow_the_candidates(rag) -> None:
    result = retrieve("cross validation", rag_root=rag, filters={"source": "sklearn"})
    assert {row["source"] for row in result["results"]} == {"sklearn"}


def test_citable_only_sources_never_become_results(rag) -> None:
    result = retrieve("robust standard errors fred", rag_root=rag, k=5)
    assert all(row["source"] != "fred" for row in result["results"])
    assert result["citable_only"]
    assert result["citable_only"][0]["text_indexed"] is False
    assert "text" not in result["citable_only"][0]


def test_a_missing_corpus_names_the_build_script(tmp_path) -> None:
    from upwell.domain.core.errors import ConfigError

    with pytest.raises(ConfigError, match="ingest_corpus"):
        retrieve("anything", rag_root=Path(tmp_path) / "missing")
