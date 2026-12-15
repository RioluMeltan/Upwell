"""The in-app Models form writes provider/model/URL back to upwell.toml."""

from __future__ import annotations

import asyncio

from textual.widgets import Button, Input, Select, Static

from upwell.tui.app import UpwellApp
from upwell.tui.widgets import Plate


def test_saving_a_custom_model_writes_config(tmp_path) -> None:
    app = UpwellApp(tmp_path)

    async def scenario() -> None:
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.press("7")
            app.query_one("#model-provider", Select).value = "custom"
            await pilot.pause()
            app.query_one("#model-name", Input).value = "my-model"
            app.query_one("#model-base-url", Input).value = "http://localhost:9000/v1"
            app.query_one("#model-save", Button).press()
            await pilot.pause()
            assert app.query_one("#plate", Plate)._stats["Model"] == "custom"
            assert "custom · my-model" in str(app.query_one("#model-current", Static).content)
            assert "my-model" in str(app.query_one("#config-summary", Static).content)

    asyncio.run(scenario())
    text = (tmp_path / "upwell.toml").read_text(encoding="utf-8")
    assert 'name = "my-model"' in text
    assert 'base_url = "http://localhost:9000/v1"' in text
    assert "[model]" in text
