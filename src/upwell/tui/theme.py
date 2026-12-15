"""Design tokens for the TUI. One palette, referenced by widgets and theme.tcss."""

from __future__ import annotations

from textual.theme import Theme

BG = "#0b0d10"
SURFACE = "#11151b"
SURFACE_HI = "#161c25"
BORDER_IDLE = "#1e2733"
BORDER_FOCUS = "#3f8fd1"
ACCENT = "#5aa9e6"
ACCENT_DIM = "#2a5f8f"
TEXT = "#d8d4c8"
MUTED = "#6f7888"
FAINT = "#3a4350"
UP = "#4ec9a0"
DOWN = "#e06c75"
WARN = "#e5c07b"

UPWELL_THEME = Theme(
    name="upwell",
    primary=BORDER_FOCUS,
    secondary=ACCENT_DIM,
    accent=ACCENT,
    foreground=TEXT,
    background=BG,
    surface=SURFACE,
    panel=SURFACE,
    success=UP,
    warning=WARN,
    error=DOWN,
    dark=True,
    variables={
        "surface-hi": SURFACE_HI,
        "border-idle": BORDER_IDLE,
        "border-focus": BORDER_FOCUS,
        "accent-dim": ACCENT_DIM,
        "muted": MUTED,
        "faint": FAINT,
        "up": UP,
        "down": DOWN,
        "warn": WARN,
        "footer-key-foreground": ACCENT,
        "footer-key-background": SURFACE,
        "footer-description-foreground": MUTED,
        "footer-description-background": SURFACE,
        "footer-foreground": MUTED,
        "footer-background": SURFACE,
        "block-cursor-background": BORDER_FOCUS,
        "block-cursor-foreground": BG,
        "input-selection-background": ACCENT_DIM,
        "input-selection-foreground": TEXT,
    },
)
