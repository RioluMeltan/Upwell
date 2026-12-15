"""Drive UpwellApp headlessly at four sizes and export grid and Access snapshots."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from textual.widgets import OptionList

from upwell.tui.app import UpwellApp

SIZES = ((80, 24), (100, 30), (120, 36), (200, 50))


async def capture(root: Path, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for width, height in SIZES:
        app = UpwellApp(root)
        async with app.run_test(size=(width, height)) as pilot:
            await pilot.pause()
            svg = app.export_screenshot()
            path = out / f"upwell-{width}x{height}.svg"
            path.write_text(svg, encoding="utf-8")
            written.append(path)

        app = UpwellApp(root)
        async with app.run_test(size=(width, height)) as pilot:
            await pilot.press("7")
            await pilot.pause()
            menu = app.query_one("#config-menu", OptionList)
            menu.highlighted = 3
            await pilot.pause()
            svg = app.export_screenshot()
            path = out / f"upwell-access-{width}x{height}.svg"
            path.write_text(svg, encoding="utf-8")
            written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Export TUI snapshots at four terminal sizes.")
    parser.add_argument("--root", default=".", help="project root the app opens")
    parser.add_argument("--out", default="runs/tui-snapshots", help="directory for SVG files")
    args = parser.parse_args()
    for path in asyncio.run(capture(Path(args.root), Path(args.out))):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
