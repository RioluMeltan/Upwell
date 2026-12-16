"""The plate: a branding slot with the animated castle glyph from ``animated_logo``."""

from __future__ import annotations

import time

from rich.text import Text
from textual.widgets import Static

from ..theme import ACCENT, ACCENT_DIM, FAINT, MUTED, TEXT
from . import animated_logo

# Fallbacks only: once mounted, the frame is sized to the plate's content box.
_GLYPH_WIDTH = 100
_GLYPH_HEIGHT = 60
_FRAME_SECONDS = 0.25

# Bitmap wordmark: 5-row block glyphs with a one-cell outline echo down-right.
_BIT_FONT: dict[str, tuple[str, ...]] = {
    "U": ("#  #", "#  #", "#  #", "#  #", "####"),
    "P": ("####", "#  #", "#  #", "####", "#   "),
    "W": ("#   #", "#   #", "# # #", "# # #", " # # "),
    "E": ("####", "#   ", "### ", "#   ", "####"),
    "L": ("#  ", "#  ", "#  ", "#  ", "###"),
}
_BIT_WORD = "UPWELL"
_BIT_GAP = 1
_WORDMARK_HEIGHT = 6


def _bitmap_rows() -> list[str]:
    """Build the UPWELL bitmap with its one-cell down-right echo."""
    glyph_rows: list[list[bool]] = [[] for _ in range(5)]
    for index, letter in enumerate(_BIT_WORD):
        glyph = _BIT_FONT[letter]
        if index:
            for row in glyph_rows:
                row.extend([False] * _BIT_GAP)
        for y, line in enumerate(glyph):
            glyph_rows[y].extend(char == "#" for char in line)
    width = len(glyph_rows[0])
    grid: list[list[str]] = []
    for y in range(_WORDMARK_HEIGHT):
        row: list[str] = []
        for x in range(width + 1):
            main = y < 5 and x < width and glyph_rows[y][x]
            echo = y > 0 and x > 0 and glyph_rows[y - 1][x - 1]
            if main:
                row.append("#")
            elif echo:
                row.append(".")
            else:
                row.append(" ")
        grid.append(row)
    return ["".join(row) for row in grid]


_BITMAP_WORDMARK = tuple(_bitmap_rows())


def _bitmap_wordmark(width: int) -> Text:
    """Render the bitmap wordmark centred in the plate width."""
    text = Text(no_wrap=True, overflow="crop")
    for row_index, row in enumerate(_BITMAP_WORDMARK):
        if row_index:
            text.append("\n")
        left = max(0, (width - len(row)) // 2)
        right = max(0, width - left - len(row))
        text.append(" " * left)
        for char in row:
            if char == "#":
                text.append("█", style=f"bold {TEXT}")
            elif char == ".":
                text.append("░", style=MUTED)
            else:
                text.append(" ")
        text.append(" " * right)
    return text


def _pad(rows: list[str], width: int, height: int) -> str:
    """Pad rows symmetrically to width × height."""
    content_w = max((len(line) for line in rows), default=0)
    content_h = len(rows)
    pad_x = max(0, (width - content_w) // 2)
    pad_y = max(0, (height - content_h) // 2)
    out = [" " * width] * pad_y
    out.extend((" " * pad_x + line).ljust(width) for line in rows)
    out.extend([" " * width] * (height - len(out)))
    return "\n".join(out[:height])


def _centre(frame: str, width: int, height: int) -> str:
    """Trim the render's blank margin and pad it symmetrically to width × height."""
    rows = frame.splitlines()
    filled = [index for index, line in enumerate(rows) if line.strip()]
    if not filled:
        return "\n".join([" " * width] * height)
    rows = rows[filled[0] : filled[-1] + 1]
    left = min(len(line) - len(line.lstrip()) for line in rows if line.strip())
    right = max(len(line.rstrip()) for line in rows if line.strip())
    rows = [line[left:right].rstrip() for line in rows]
    content_w = max(len(line) for line in rows)
    content_h = len(rows)
    if content_w > width:
        rows = [line[:width] for line in rows]
        content_h = min(content_h, height)
    if content_h > height:
        rows = rows[:height]
    return _pad(rows, width, height)


# A fixed hitbox per canvas size: the union of every phase's visible content.
# Cropping to this box (rather than each frame's own bbox) keeps the castle
# still while the flag waves inside it.
_HITBOXES: dict[tuple[int, int], tuple[int, int, int, int]] = {}


def _hitbox(
    width: int,
    height: int,
    *,
    samples: int = 12,
    span: float = 8.0,
) -> tuple[int, int, int, int]:
    key = (width, height)
    cached = _HITBOXES.get(key)
    if cached is not None:
        return cached
    left, top, right, bottom = width, height, 0, 0
    for index in range(samples):
        frame = _GLYPH(span * index / samples, width, height)
        for y, line in enumerate(frame.splitlines()):
            stripped = line.rstrip()
            if not stripped.strip():
                continue
            line_left = len(stripped) - len(stripped.lstrip())
            left = min(left, line_left)
            right = max(right, len(stripped))
            top = min(top, y)
            bottom = max(bottom, y)
    if right <= left or bottom <= top:
        box = (0, 0, width - 1, height - 1)
    else:
        box = (
            max(0, left - 1),
            max(0, top - 1),
            min(width - 1, right + 1),
            min(height - 1, bottom + 1),
        )
    _HITBOXES[key] = box
    return box


def _crop(frame: str, box: tuple[int, int, int, int]) -> list[str]:
    """Crop to a fixed box, keeping every row exactly the box width.

    Rows must not be re-trimmed here: ``_pad`` centres on the longest row, so a
    variable-width crop would move the castle by a cell as the flag swings.
    """
    lines = frame.splitlines()
    left, top, right, bottom = box
    box_width = right - left + 1
    return [
        (lines[y] if y < len(lines) else "")[left : right + 1].ljust(box_width)
        for y in range(top, bottom + 1)
    ]


def _render_frame(elapsed: float, width: int, height: int) -> str:
    raw = _GLYPH(elapsed, width, height)
    return _pad(_crop(raw, _hitbox(width, height)), width, height)


def _GLYPH(elapsed: float, width: int = _GLYPH_WIDTH, height: int = _GLYPH_HEIGHT) -> str:
    """One frame of the animated logo, rendered into the plate's cell slot.

    The camera is fixed: only the flag is time-dependent, so the castle cannot
    drift a cell left or right as the flag swings.
    """
    verts, tris = animated_logo.build_scene(elapsed)
    return animated_logo.render(
        verts,
        tris,
        width,
        height,
        animated_logo.AZ_BASE,
        animated_logo.ELEV_BASE,
        animated_logo.DIST_BASE,
        animated_logo.TARGET,
        min(height * 3.8, width * 3.5),
        True,
    )


def _glyph_style(char: str) -> str | None:
    if char in "#%@":
        return TEXT
    if char in "=+*":
        return ACCENT
    if char in ":-.":
        return ACCENT_DIM
    return None


def _styled_frame(frame: str) -> Text:
    text = Text(no_wrap=True, overflow="crop")
    for row, line in enumerate(frame.splitlines()):
        if row:
            text.append("\n")
        run = ""
        style: str | None = None
        for char in line:
            char_style = _glyph_style(char)
            if char_style != style and run:
                text.append(run, style=style)
                run = ""
            style = char_style
            run += char
        if run:
            text.append(run, style=style)
    return text


class Plate(Static):
    def __init__(self, *, animated: bool = True, **kwargs) -> None:
        self._started = time.monotonic()
        self._stats: dict[str, str] = {}
        self._animated = animated
        self._timer = None
        super().__init__(Text(""), **kwargs)

    def set_animated(self, enabled: bool) -> None:
        self._animated = bool(enabled)
        if self._animated and self._timer is None:
            self._timer = self.set_interval(_FRAME_SECONDS, self._tick)
        elif not self._animated and self._timer is not None:
            self._timer.stop()
            self._timer = None

    def set_stats(self, stats: dict[str, str]) -> None:
        self._stats = dict(stats)
        self._tick()

    def on_mount(self) -> None:
        self._tick()
        if self._animated:
            self._timer = self.set_interval(_FRAME_SECONDS, self._tick)

    def on_resize(self, _event) -> None:
        self._tick()

    def _tick(self) -> None:
        self.update(self._content())

    def _glyph_size(self) -> tuple[int, int]:
        size = self.content_size
        if size.width <= 8 or size.height <= 8:
            return 24, 14
        if self.has_class("compact"):
            return size.width, max(8, min(size.height, 28))
        reserved = 4 + (1 + len(self._stats) if self._stats else 0) + (_WORDMARK_HEIGHT - 1)
        return size.width, max(8, min(size.height - reserved, 28))

    def _content(self) -> Text:
        width, height = self._glyph_size()
        frame = _render_frame(time.monotonic() - self._started, width, height)
        text = _styled_frame(frame)
        if self.has_class("compact"):
            return text
        text.append("\n")
        text.append_text(_bitmap_wordmark(width))
        text.append("\n")
        text.append("quant".center(width), style=MUTED)
        text.append("\n")
        text.append("harness".center(width), style=MUTED)
        if self._stats:
            text.append("\n")
            text.append("─" * width, style=FAINT)
            for label, value in self._stats.items():
                name = label.upper()[:8]
                room = max(1, width - 8)
                shown = str(value)[:room]
                text.append("\n")
                text.append(f"{name:<8}", style=MUTED)
                text.append(shown.rjust(room), style=TEXT)
        return text
