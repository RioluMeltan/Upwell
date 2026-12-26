"""Literal exception messages explain what happened and what to do next."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "upwell"


def test_literal_error_messages_follow_what_happened_what_to_do() -> None:
    checked = 0
    for path in sorted(ROOT.rglob("*.py")):
        if "tempCodeRunnerFile" in path.name:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call):
                continue
            if not node.exc.args:
                continue
            arg = node.exc.args[0]
            if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
                continue
            message = arg.value
            what, separator, todo = message.partition("; ")
            assert separator, f"{path}:{node.lineno}: missing action clause: {message!r}"
            assert what.strip(), f"{path}:{node.lineno}: missing what-happened clause"
            assert todo.strip(), f"{path}:{node.lineno}: missing what-to-do clause"
            checked += 1
    assert checked >= 257
