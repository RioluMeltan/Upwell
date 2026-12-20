"""Corpus profiles: essential, standard, all; pipeline lives in the package."""

from __future__ import annotations

import json

import pytest

from upwell.cli import build_parser
from upwell.domain.core.errors import ConfigError
from upwell.domain.skills import SkillRegistry
from upwell.install import CORPUS_PROFILES, install_corpus, install_skills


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


def _fake_skills_source(root):
    source = root / "source-skills"
    for name in ("alpha", "beta"):
        folder = source / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Use when testing {name}.\nversion: 1.0.0\n"
            f"requires:\n  tools: []\n  asset_classes: []\n  extras: []\n"
            f'gates:\n  - "{name} gate"\nartifacts: []\nscope: quant\n---\n\n# {name}\n',
            encoding="utf-8",
        )
    template = source / "_template"
    template.mkdir()
    (template / "SKILL.md").write_text("template", encoding="utf-8")
    return source


def test_install_skills_copies_selected_skills_and_skips_template(tmp_path) -> None:
    source = _fake_skills_source(tmp_path)
    project = tmp_path / "project"
    result = install_skills(project, source=source, out=lambda _: None)
    assert result["target"] == "project"
    assert result["installed"] == ["alpha", "beta"]
    assert result["skipped"] == []
    assert (project / ".upwell" / "skills" / "alpha" / "SKILL.md").is_file()
    assert not (project / ".upwell" / "skills" / "_template").exists()

    again = install_skills(project, source=source, out=lambda _: None)
    assert again["installed"] == []
    assert again["skipped"] == ["alpha", "beta"]

    only = install_skills(project, source=source, names=["beta"], force=True, out=lambda _: None)
    assert only["installed"] == ["beta"]
    assert only["skipped"] == []


def test_install_skills_supports_user_root_and_rejects_unknown(tmp_path) -> None:
    source = _fake_skills_source(tmp_path)
    user_dir = tmp_path / "user-skills"
    result = install_skills(
        tmp_path / "unused", source=source, user=True, user_root=user_dir, out=lambda _: None
    )
    assert result["target"] == "user"
    assert (user_dir / "alpha" / "SKILL.md").is_file()
    with pytest.raises(ConfigError, match="unknown skill"):
        install_skills(tmp_path / "project", source=source, names=["nope"], out=lambda _: None)


def test_installed_bundled_skills_are_discovered_by_the_registry(tmp_path) -> None:
    result = install_skills(tmp_path, out=lambda _: None)
    assert result["count"] == 8
    registry = SkillRegistry(
        root=tmp_path,
        bundled_root=tmp_path / "missing-bundled",
        user_root=tmp_path / "missing-user",
    )
    assert len(registry.names()) == 8
    assert "compiled-kernels" in registry.names()


def test_cli_exposes_install_skills() -> None:
    parser = build_parser()
    args = parser.parse_args(["install", "skills", "split-hygiene", "--root", "proj", "--force"])
    assert args.command == "install"
    assert args.install_action == "skills"
    assert args.names == ["split-hygiene"]
    assert args.root == "proj"
    assert args.force is True
    user_args = parser.parse_args(["install", "skills", "--user"])
    assert user_args.user is True
