"""Widgets for the frame, the delegation grid and the strips."""

from __future__ import annotations

from .access_form import AccessForm
from .agent_tile import AgentTile, TileState
from .config_forms import AgentForm, CostsForm, DataForm, KeysForm, SourcesView
from .model_form import ModelForm
from .plate import Plate
from .saved_entries import SavedEntries
from .status_strip import StatusStrip

__all__ = [
    "AccessForm",
    "AgentForm",
    "AgentTile",
    "CostsForm",
    "DataForm",
    "KeysForm",
    "ModelForm",
    "Plate",
    "SavedEntries",
    "SourcesView",
    "StatusStrip",
    "TileState",
]
