"""In-app model settings: pick a preset or add a custom OpenAI-compatible endpoint."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Input, Select, Static

from upwell.agent.keys import KeyStore
from upwell.agent.providers import PRESETS, preset_choices


class ModelForm(Vertical):
    def compose(self) -> ComposeResult:
        config = self.app.config
        provider = str(config.get("model.provider"))
        preset = PRESETS.get(provider, PRESETS["openai"])
        model = str(config.get("model.name") or preset.default_model)
        base_url = str(config.get("model.base_url") or preset.base_url or "")
        env = str(config.get("model.api_key_env") or preset.api_key_env or "")
        yield Static("models — pick a provider or add a custom endpoint", id="model-title")
        with Horizontal():
            yield Select(
                preset_choices(),
                value=provider if provider in PRESETS else "openai",
                allow_blank=False,
                id="model-provider",
            )
            yield Input(model, placeholder="model id", id="model-name")
        with Horizontal():
            yield Input(base_url, placeholder="base URL (OpenAI-compatible)", id="model-base-url")
            yield Input(env, placeholder="API key env var", id="model-key-env")
        with Horizontal():
            yield Input(
                password=True,
                placeholder="API key (stored in the OS keyring)",
                id="model-key",
            )
            yield Button("Save model", id="model-save", variant="primary")
        yield Static("", id="model-status")

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id != "model-provider" or event.value is None:
            return
        preset = PRESETS.get(str(event.value))
        if preset is None:
            return
        self.query_one("#model-name", Input).value = preset.default_model
        self.query_one("#model-base-url", Input).value = preset.base_url or ""
        self.query_one("#model-key-env", Input).value = preset.api_key_env or ""

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "model-save":
            return
        provider = str(self.query_one("#model-provider", Select).value)
        model = self.query_one("#model-name", Input).value.strip()
        base_url = self.query_one("#model-base-url", Input).value.strip()
        env = self.query_one("#model-key-env", Input).value.strip()
        secret = self.query_one("#model-key", Input).value.strip()
        status = self.query_one("#model-status", Static)

        config = (
            self.app.config.with_value("model.provider", provider)
            .with_value("model.name", model)
            .with_value("model.base_url", base_url)
            .with_value("model.api_key_env", env)
        )
        path = config.save(self.app.root)
        self.app.config = config
        if secret:
            try:
                KeyStore().set(provider, secret)
            except Exception as exc:  # keyring is optional; say why it failed
                status.update(f"Saved {path.name}; key not stored: {exc}")
                return
            self.query_one("#model-key", Input).value = ""
            status.update(f"Saved {path.name}; key stored in the OS keyring")
        else:
            status.update(f"Saved {path.name}")
