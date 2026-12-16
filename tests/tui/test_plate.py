"""The plate glyph is the animated logo, not the old static block mark."""

from __future__ import annotations

from upwell.tui.widgets.plate import (
    _BITMAP_WORDMARK,
    _GLYPH,
    Plate,
    _bitmap_wordmark,
    _centre,
    _hitbox,
    _render_frame,
)


def test_glyph_frame_has_the_requested_shape() -> None:
    frame = _GLYPH(0.0, width=14, height=9)
    lines = frame.splitlines()
    assert len(lines) == 9
    assert all(len(line) == 14 for line in lines)
    assert frame.strip()


def test_centre_trims_and_pads_symmetrically() -> None:
    lines = _centre("  xx \n xxx", width=7, height=4).splitlines()
    assert len(lines) == 4
    assert all(len(line) == 7 for line in lines)
    assert lines[0] == "       "
    assert lines[1] == "   xx  "
    assert lines[2] == "  xxx  "
    assert lines[3] == "       "


def test_centre_never_exceeds_the_slot() -> None:
    lines = _centre("x" * 20 + "\n" + "y" * 20, width=10, height=2).splitlines()
    assert all(len(line) == 10 for line in lines)


def _base_left(frame: str) -> int:
    lines = [line for line in frame.splitlines() if line.strip()]
    return len(lines[-1]) - len(lines[-1].lstrip())


def test_the_castle_does_not_shift_when_the_flag_moves() -> None:
    frames = [_render_frame(t, 29, 28) for t in (0.0, 0.4, 0.9, 1.7, 2.3, 3.1, 4.4, 5.8, 7.2)]
    assert len(set(frames)) > 1
    assert len({_base_left(frame) for frame in frames}) == 1


def test_the_hitbox_is_stable_for_a_canvas_size() -> None:
    assert _hitbox(29, 28) == _hitbox(29, 28)
    left, top, right, bottom = _hitbox(29, 28)
    assert 0 <= left <= right < 29
    assert 0 <= top <= bottom < 28


def test_plate_renders_a_sectioned_stats_block() -> None:
    plate = Plate()
    plate._stats = {"Runs": "3", "Feed": "demo"}
    plain = plate._content().plain
    assert "─" in plain
    assert "RUNS" in plain
    assert "demo" in plain


def test_glyph_animates_over_time() -> None:
    assert _GLYPH(0.0) != _GLYPH(0.75)


def test_wordmark_is_a_bitmap_font_with_an_offset_outline() -> None:
    assert len(_BITMAP_WORDMARK) == 6
    assert all(len(row) == 29 for row in _BITMAP_WORDMARK)
    assert "#" in _BITMAP_WORDMARK[0]
    assert "." in _BITMAP_WORDMARK[-1]
    rendered = _bitmap_wordmark(29).plain.splitlines()
    assert len(rendered) == 6
    assert "█" in rendered[0]
    assert "░" in rendered[-1]
    assert all(len(row) == 29 for row in rendered)
