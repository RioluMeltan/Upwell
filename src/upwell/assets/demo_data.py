"""Bundled, offline demo data. Committed, licence-clean, generated from a seed."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path
from typing import Any

from upwell.domain.core.errors import ConfigError
from upwell.domain.data.instruments import Alias, Instrument, InstrumentMaster
from upwell.domain.data.store import LakeStore

DEMO_ROOT = Path(__file__).resolve().parent / "demo"

_BAR_FILES = ("bars_SPY.csv", "bars_BTC-USD.csv")
_NUMERIC = {"open", "high", "low", "close"}
_INTEGER = {"volume"}
_DATE_FIELDS = {"valid_from", "valid_to", "delisted_at"}


def _instrument_from_dict(item: dict[str, Any]) -> Instrument:
    data = dict(item)
    for key in _DATE_FIELDS:
        if data.get(key):
            data[key] = date.fromisoformat(str(data[key]))
    aliases = []
    for alias in data.pop("aliases", []) or []:
        alias_data = dict(alias)
        for key in _DATE_FIELDS:
            if alias_data.get(key):
                alias_data[key] = date.fromisoformat(str(alias_data[key]))
        aliases.append(Alias(**alias_data))
    return Instrument(**data, aliases=tuple(aliases))


def load_instruments() -> InstrumentMaster:
    path = DEMO_ROOT / "instruments.json"
    if not path.exists():
        raise ConfigError(f"demo instruments are missing: {path}")
    master = InstrumentMaster()
    for item in json.loads(path.read_text(encoding="utf-8")):
        master.add(_instrument_from_dict(item))
    return master


def load_bars() -> dict[str, list[dict[str, Any]]]:
    bars: dict[str, list[dict[str, Any]]] = {}
    for filename in _BAR_FILES:
        path = DEMO_ROOT / filename
        if not path.exists():
            raise ConfigError(f"demo bars are missing: {path}")
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for key in _NUMERIC:
                    row[key] = float(row[key])
                for key in _INTEGER:
                    row[key] = int(row[key])
                bars.setdefault(row["instrument_id"], []).append(row)
    return bars


def install_demo(lake: LakeStore, instruments: InstrumentMaster | None = None) -> None:
    """Load the fixture into the parquet lake once; a second call is a no-op."""
    master = instruments or load_instruments()
    for instrument_id, rows in load_bars().items():
        instrument = master.get(instrument_id)
        if lake.has(
            instrument_id,
            asset_class=instrument.asset_class,
            venue=instrument.venue,
            freq="1d",
        ):
            continue
        lake.put(
            rows,
            instrument_id=instrument_id,
            asset_class=instrument.asset_class,
            venue=instrument.venue,
            freq="1d",
        )
