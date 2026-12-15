from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from upwell.domain import skills
from upwell.domain.skills import (
    Availability,
    SkillCapError,
    SkillRegistry,
    SkillRequirementError,
    copy_gates_to_manifest,
    gates_for_manifest,
    mark_gate,
    mark_gate_skipped,
    mark_incomplete,
)


def _write_skill(
    root: Path,
    name: str,
    *,
    description: str,
    body: str,
    requires: str = "  tools: [bars]\n  asset_classes: [equity, crypto]\n  extras: []\n",
    gates: tuple[str, ...] = ("the check is recorded", "the control run is shown"),
) -> Path:
    gate_lines = "\n".join(f'  - "{gate}"' for gate in gates)
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    text = (
        "---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        "version: 1.0.0\n"
        "requires:\n"
        f"{requires}"
        "gates:\n"
        f"{gate_lines}\n"
        "artifacts: [report]\n"
        "scope: quant\n"
        "---\n\n"
        f"{body}\n"
    )
    path = directory / "SKILL.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_bundled_index_has_names_and_descriptions_only(tmp_path: Path) -> None:
    registry = SkillRegistry(root=tmp_path, user_root=tmp_path / "no-user")
    names = registry.names()
    assert "split-hygiene" in names
    assert "leakage-audit" in names
    assert len(names) >= 8
    rows = registry.index()
    assert rows
    for row in rows:
        assert set(row) == {"name", "description"}
        assert row["description"]
        assert "body" not in row
        assert "gates" not in row
    assert all("SKILL.md" not in str(value) for row in rows for value in row.values())

    listed = registry.list_skills()
    split = next(item for item in listed if item["name"] == "split-hygiene")
    assert split["requires"]["tools"] == ["bars", "fit", "walkforward", "sweep", "artifact"]
    assert "requirements_met" in split
    assert "body" not in split


def test_frontmatter_parser_handles_nested_lists_and_shadowing(tmp_path: Path) -> None:
    bundled = tmp_path / "bundled"
    project = tmp_path / "project"
    _write_skill(
        bundled,
        "shared-skill",
        description="Use when the bundled version should be shadowed.",
        body="# bundled body\nBUNDLED-MARKER",
    )
    _write_skill(
        project / ".upwell" / "skills",
        "shared-skill",
        description="Use when the project version should win.",
        body="# project body\nPROJECT-MARKER",
        requires=("  tools: [bars, backtest]\n  asset_classes: [equity]\n  extras: [data, text]\n"),
        gates=("gate one: quoted colon", "gate two"),
    )
    registry = SkillRegistry(
        root=project,
        bundled_root=bundled,
        user_root=tmp_path / "no-user",
    )
    assert registry.names() == ["shared-skill"]
    skill = registry.get("shared-skill")
    assert skill.source == "project"
    assert skill.shadowed_from == "bundled"
    assert skill.description == "Use when the project version should win."
    assert skill.requires.tools == ("bars", "backtest")
    assert skill.requires.asset_classes == ("equity",)
    assert skill.requires.extras == ("data", "text")
    assert skill.gates == ("gate one: quoted colon", "gate two")

    loaded = registry.load(
        "shared-skill",
        availability=Availability(
            tools=frozenset({"bars", "backtest"}),
            asset_classes=frozenset({"equity"}),
            extras=frozenset({"data", "text"}),
        ),
    )
    assert "PROJECT-MARKER" in loaded.body
    assert "BUNDLED-MARKER" not in loaded.body
    assert "gates:" not in loaded.body
    assert loaded.sha256 == skills._body_sha256(loaded.body)


def test_body_loads_on_match_and_calls_are_capped_at_two(tmp_path: Path) -> None:
    root = tmp_path / "bundled"
    _write_skill(
        root,
        "alpha-momentum",
        description="Use when momentum backtest validation needs a procedure.",
        body="# alpha\nALPHA-BODY",
    )
    _write_skill(
        root,
        "beta-momentum",
        description="Use when momentum backtest results look too good.",
        body="# beta\nBETA-BODY",
    )
    _write_skill(
        root,
        "gamma-momentum",
        description="Use when momentum backtest costs need a check.",
        body="# gamma\nGAMMA-BODY",
    )
    registry = SkillRegistry(
        root=tmp_path,
        bundled_root=root,
        user_root=tmp_path / "no-user",
    )
    availability = Availability(tools=frozenset({"bars"}))
    # Level 0 index still has no bodies.
    assert all("BODY" not in row["description"] for row in registry.index())

    matches = registry.match("momentum backtest validation", availability=availability)
    assert len(matches) == 2
    assert all("BODY" in loaded.body for loaded in matches)

    searched = registry.search("momentum backtest")
    assert len(searched) == 3
    assert all(
        match.skill.name in {"alpha-momentum", "beta-momentum", "gamma-momentum"}
        for match in searched
    )

    session = registry.session(availability=availability)
    session.begin_turn()
    first = session.match("momentum backtest validation")
    assert len(first) == 2
    assert len(session.loaded_names) == 2
    # Explicit load wins a slot over a router-selected skill.
    loaded = session.load("gamma-momentum", explicit=True)
    assert loaded.name == "gamma-momentum"
    assert len(session.loaded_names) == 2
    assert "gamma-momentum" in session.loaded_names

    # The hard cap still holds when every slot is explicit.
    explicit_session = registry.session(availability=availability)
    explicit_session.load("alpha-momentum")
    explicit_session.load("beta-momentum")
    with pytest.raises(SkillCapError):
        explicit_session.load("gamma-momentum")


def test_requires_blocks_body_when_tool_is_absent(tmp_path: Path) -> None:
    root = tmp_path / "bundled"
    _write_skill(
        root,
        "news-skill",
        description="Use when news sentiment needs a point-in-time check.",
        body="# news\nNEWS-MARKER",
        requires=("  tools: [bars, news]\n  asset_classes: [equity, crypto]\n  extras: [data]\n"),
    )
    registry = SkillRegistry(
        root=tmp_path,
        bundled_root=root,
        user_root=tmp_path / "no-user",
    )
    availability = Availability(tools=frozenset({"bars"}), extras=frozenset({"data"}))
    assert registry.list_skills(availability=availability)[0]["requirements_met"] is False
    missing = registry.missing_requirements("news-skill", availability=availability)
    assert any("enable news or skip this skill" in item for item in missing)
    with pytest.raises(SkillRequirementError, match="enable news or skip this skill"):
        registry.load("news-skill", availability=availability)
    # The router skips an unmet skill instead of loading its body.
    assert registry.match("news sentiment point-in-time", availability=availability) == []

    missing_extra = Availability(tools=frozenset({"bars", "news"}), extras=frozenset({"other"}))
    with pytest.raises(SkillRequirementError, match="install optional extra"):
        registry.load("news-skill", availability=missing_extra)

    loaded = registry.load(
        "news-skill",
        availability=Availability(tools=frozenset({"bars", "news"}), extras=frozenset({"data"})),
    )
    assert "NEWS-MARKER" in loaded.body


def test_gates_appear_in_manifest_and_skipping_marks_incomplete(tmp_path: Path) -> None:
    root = tmp_path / "bundled"
    _write_skill(
        root,
        "gated-skill",
        description="Use when a procedure with falsifiable gates runs.",
        body="# gated\nBODY-TEXT-SHOULD-NOT-LEAK",
        gates=("purge is asserted", "control run is shown"),
    )
    registry = SkillRegistry(
        root=tmp_path,
        bundled_root=root,
        user_root=tmp_path / "no-user",
    )
    loaded = registry.load("gated-skill")
    manifest: dict[str, Any] = {"run_id": "run_test", "status": "ok"}
    copy_gates_to_manifest(manifest, [loaded])
    assert manifest["incomplete"] is False
    assert len(manifest["gates"]) == 2
    assert manifest["gates"][0]["skill"] == "gated-skill"
    assert manifest["gates"][0]["status"] == "pending"
    assert manifest["gates"][0]["sha256"] == loaded.sha256
    assert manifest["skills"][0]["sha256"] == loaded.sha256
    assert "BODY-TEXT-SHOULD-NOT-LEAK" not in str(manifest)

    first_gate = manifest["gates"][0]["id"]
    second_gate = manifest["gates"][1]["id"]
    mark_gate(manifest, first_gate, "passed")
    assert manifest["incomplete"] is False
    mark_gate_skipped(manifest, second_gate, detail="run stopped early")
    assert manifest["incomplete"] is True
    assert second_gate in manifest["incomplete_gates"]
    assert manifest["gates"][1]["status"] == "skipped"

    fresh = gates_for_manifest([loaded])
    assert fresh["incomplete"] is False
    assert len(fresh["gates"]) == 2
    mark_incomplete(fresh, reason="human skipped review")
    assert fresh["incomplete"] is True
    assert fresh["incomplete_reasons"] == ["human skipped review"]


def test_check_reports_bundled_ok_and_catches_malformed_skills(tmp_path: Path) -> None:
    registry = SkillRegistry(root=tmp_path, user_root=tmp_path / "no-user")
    bundled = registry.list_skills()
    all_tools = sorted({tool for row in bundled for tool in row["requires"]["tools"]})
    all_extras = sorted({extra for row in bundled for extra in row["requires"]["extras"]})
    availability = Availability(tools=frozenset(all_tools), extras=frozenset(all_extras))
    report = registry.check(availability=availability)
    assert report["ok"] is True, report["issues"]
    assert report["count"] >= 8

    bad_root = tmp_path / "bad-bundled"
    bad_dir = bad_root / "wrong-dir"
    bad_dir.mkdir(parents=True)
    (bad_dir / "SKILL.md").write_text(
        "---\n"
        "name: wrong-name\n"
        "description: Use when something is broken.\n"
        "version: nope\n"
        "requires:\n"
        "  tools: [bars]\n"
        "gates: []\n"
        "---\n\n"
        "# body\n",
        encoding="utf-8",
    )
    malformed = SkillRegistry(
        root=tmp_path / "project",
        bundled_root=bad_root,
        user_root=tmp_path / "no-user",
    )
    bad_report = malformed.check(availability=Availability(tools=frozenset({"bars"})))
    assert bad_report["ok"] is False
    codes = {issue["code"] for issue in bad_report["issues"]}
    assert {"name_mismatch", "bad_version", "missing_gates"} <= codes

    # Module-level helpers used by `upwell skills check` and the skill tool.
    listed = skills.list_skills(
        tmp_path,
        bundled_root=bad_root,
        user_root=tmp_path / "no-user",
        availability=Availability(tools=frozenset({"bars"})),
    )
    assert listed[0]["name"] == "wrong-name"
    found = skills.search(
        "broken",
        tmp_path,
        bundled_root=bad_root,
        user_root=tmp_path / "no-user",
        availability=Availability(tools=frozenset({"bars"})),
    )
    assert found and found[0]["name"] == "wrong-name"
