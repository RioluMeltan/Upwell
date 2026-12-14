"""The bundled fixture is committed, deterministic and installs into the lake once."""

from __future__ import annotations

from upwell.assets.demo_data import DEMO_ROOT, install_demo, load_bars, load_instruments
from upwell.domain.data.store import LakeStore


def test_fixture_ships_with_the_package() -> None:
    assert (DEMO_ROOT / "instruments.json").is_file()
    assert (DEMO_ROOT / "bars_SPY.csv").is_file()
    assert (DEMO_ROOT / "bars_BTC-USD.csv").is_file()


def test_instruments_resolve_both_asset_classes() -> None:
    master = load_instruments()
    assert len(master) == 2
    spy = master.resolve("SPY", venue="us", as_of="2024-12-31")
    btc = master.resolve("BTC-USD", venue="coinbase", as_of="2024-12-31")
    assert spy.instrument_id == "eq_us_SPY"
    assert btc.instrument_id == "cx_coinbase_BTC-USD"


def test_bars_cover_the_demo_window() -> None:
    bars = load_bars()
    spy = bars["eq_us_SPY"]
    btc = bars["cx_coinbase_BTC-USD"]
    assert len(spy) > 1_000
    assert len(btc) > 2_000
    assert spy[0]["ts"] == "2019-01-02"
    assert all(
        {"instrument_id", "ts", "open", "high", "low", "close", "volume"} <= set(row) for row in spy
    )


def test_install_is_idempotent(tmp_path) -> None:
    lake = LakeStore(tmp_path)
    master = load_instruments()
    install_demo(lake, master)
    first = lake.read("eq_us_SPY", asset_class="equity", venue="us", freq="1d").num_rows
    install_demo(lake, master)
    second = lake.read("eq_us_SPY", asset_class="equity", venue="us", freq="1d").num_rows
    assert first == second == len(load_bars()["eq_us_SPY"])


def test_the_fixture_is_small_enough_to_commit() -> None:
    total = sum(path.stat().st_size for path in DEMO_ROOT.glob("*") if path.is_file())
    assert total < 1_000_000
