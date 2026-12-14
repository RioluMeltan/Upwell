"""Corpus profiles: essential, standard, all; pipeline lives in the package."""

from __future__ import annotations

import json

import pytest

from upwell.cli import build_parser
from upwell.domain.core.errors import ConfigError
from upwell.install import CORPUS_PROFILES, install_corpus


def test_profiles_grow_from_essential_to_all() -> None:
    assert set(CORPUS_PROFILES["essential"]) < set(CORPUS_PROFILES["standard"])
    assert set(CORPUS_PROFILES["standard"]) < set(CORPUS_PROFILES["all"])


def test_essential_installs_only_the_core_sources(tmp_path) -> None:
    seen: list[dict] = []

    def fake_ingest(root, *, sources, limit, out):
        seen.append({"root": root, "sources": sources, "limit": limit})
        return [{"id": "a"}, {"id": "b"}]

    def fake_embed(root):
        seen.append({"embed": str(root)})
        return {"n": 2}

    result = install_corpus(
        tmp_path,
        profile="essential",
        ingest_fn=fake_ingest,
        embed_fn=fake_embed,
        out=lambda _: None,
    )
    assert result["sources"] == ["statsmodels", "nist"]
    assert result["chunks"] == 2
    assert result["embedded"] is True
    assert result["index"] == {"n": 2}
    assert seen[0]["sources"] == ["statsmodels", "nist"]


def test_all_installs_every_available_source(tmp_path) -> None:
    seen: list[list[str]] = []

    def fake_ingest(root, *, sources, limit, out):
        seen.append(list(sources))
        return []

    result = install_corpus(
        tmp_path,
        profile="all",
        ingest_fn=fake_ingest,
        embed_fn=lambda root: {},
        out=lambda _: None,
    )
    assert result["sources"] == ["statsmodels", "nist", "sklearn", "sec"]
    assert seen == [["statsmodels", "nist", "sklearn", "sec"]]


def test_no_embed_skips_the_index(tmp_path) -> None:
    called: list[bool] = []

    result = install_corpus(
        tmp_path,
        profile="essential",
        ingest_fn=lambda root, *, sources, limit, out: [],
        embed=False,
        out=lambda _: None,
    )
    assert result["embedded"] is False
    assert result["index"] is None
    assert called == []


def test_unknown_profile_is_refused(tmp_path) -> None:
    with pytest.raises(ConfigError, match="profile"):
        install_corpus(tmp_path, profile="magic", ingest_fn=lambda *a, **k: [])


def test_build_index_works_from_the_package(tmp_path) -> None:
    from upwell.rag.embed import build_index

    corpus = tmp_path / "rag" / "corpus"
    corpus.mkdir(parents=True)
    chunks = [
        {"id": "a", "source": "nist", "section": "s", "text": "control chart variance"},
        {"id": "b", "source": "nist", "section": "s", "text": "robust standard errors"},
    ]
    (corpus / "chunks.jsonl").write_text(
        "\n".join(json.dumps(chunk) for chunk in chunks) + "\n", encoding="utf-8"
    )
    meta = build_index(tmp_path)
    assert meta["n"] == 2
    assert (tmp_path / "rag" / "index" / "vectors.f32").exists()


def test_cli_exposes_the_three_profiles() -> None:
    parser = build_parser()
    for flag, expected in (
        ("--essential", "essential"),
        ("--standard", "standard"),
        ("--all", "all"),
    ):
        args = parser.parse_args(["install", "corpus", flag, "--no-embed", "--root", "proj"])
        assert args.profile == expected
        assert args.root == "proj"
