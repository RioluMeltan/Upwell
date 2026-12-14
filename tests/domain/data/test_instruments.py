"""An instrument is not a ticker: identity survives renames, delistings and venues."""

from __future__ import annotations

from datetime import date

import pytest

from upwell.domain.core.errors import AmbiguousInstrument, InstrumentNotFound
from upwell.domain.data.instruments import Alias, AssetClass, Instrument, InstrumentMaster


def meta() -> Instrument:
    return Instrument.equity(
        "us",
        "META",
        aliases=(Alias("FB", valid_to=date(2022, 6, 9)),),
        valid_from=date(2012, 5, 18),
    )


def test_equity_identity_is_built_from_venue_and_ticker() -> None:
    instrument = Instrument.equity("us", "meta")
    assert instrument.instrument_id == "eq_us_META"
    assert instrument.ticker == "META"
    assert instrument.asset_class is AssetClass.EQUITY
    assert instrument.currency == "USD"


def test_crypto_identity_is_built_from_base_quote() -> None:
    instrument = Instrument.crypto("binance", "btc", "usdt")
    assert instrument.instrument_id == "cx_binance_BTC-USDT"
    assert instrument.base == "BTC"
    assert instrument.quote == "USDT"
    assert instrument.fractional is True


def test_equity_requires_a_ticker() -> None:
    with pytest.raises(ValueError, match="ticker"):
        Instrument.equity("us", "")


def test_crypto_requires_base_and_quote() -> None:
    with pytest.raises(ValueError, match="base"):
        Instrument.crypto("binance", "", "USDT")
    with pytest.raises(ValueError, match="quote"):
        Instrument.crypto("binance", "BTC", "")


def test_asset_class_accepts_a_plain_string() -> None:
    instrument = Instrument(
        instrument_id="eq_us_X",
        asset_class="equity",
        venue="us",
        ticker="X",
        currency="USD",
    )
    assert instrument.asset_class is AssetClass.EQUITY


def test_resolve_follows_a_rename_at_the_right_date() -> None:
    master = InstrumentMaster()
    master.add(meta())
    assert master.resolve("FB", venue="us", as_of=date(2021, 1, 1)).instrument_id == "eq_us_META"
    assert master.resolve("meta", venue="us", as_of=date(2023, 1, 1)).instrument_id == "eq_us_META"


def test_resolve_refuses_a_name_outside_its_validity() -> None:
    master = InstrumentMaster()
    master.add(meta())
    with pytest.raises(InstrumentNotFound):
        master.resolve("FB", venue="us", as_of=date(2023, 1, 1))


def test_resolve_refuses_before_an_instrument_exists() -> None:
    master = InstrumentMaster()
    master.add(meta())
    with pytest.raises(InstrumentNotFound):
        master.resolve("META", venue="us", as_of=date(2010, 1, 1))


def test_crypto_tickers_resolve_with_or_without_separators() -> None:
    master = InstrumentMaster()
    master.add(
        Instrument.crypto(
            "binance",
            "BTC",
            "USDT",
            aliases=(Alias("XBTUSDT", valid_to=date(2019, 6, 1)),),
        )
    )
    expected = "cx_binance_BTC-USDT"
    assert (
        master.resolve("BTCUSDT", venue="binance", as_of=date(2020, 1, 1)).instrument_id == expected
    )
    assert (
        master.resolve("btc-usdt", venue="binance", as_of=date(2020, 1, 1)).instrument_id
        == expected
    )
    assert (
        master.resolve("XBTUSDT", venue="binance", as_of=date(2018, 1, 1)).instrument_id == expected
    )


def test_duplicate_instrument_ids_are_refused() -> None:
    master = InstrumentMaster()
    master.add(meta())
    with pytest.raises(ValueError, match="already"):
        master.add(meta())


def test_ambiguous_resolution_is_refused() -> None:
    master = InstrumentMaster()
    master.add(Instrument.equity("us", "AAA"))
    master.add(
        Instrument(
            instrument_id="eq_us_OTHER",
            asset_class="equity",
            venue="us",
            ticker="AAA",
            currency="USD",
        )
    )
    with pytest.raises(AmbiguousInstrument):
        master.resolve("AAA", venue="us", as_of=date(2026, 1, 1))


def test_at_includes_delisted_names_while_they_were_listed() -> None:
    master = InstrumentMaster()
    master.add(meta())
    master.add(
        Instrument.equity(
            "us",
            "OLD",
            valid_from=date(2000, 1, 1),
            valid_to=date(2015, 6, 1),
            delisted_at=date(2015, 6, 1),
        )
    )
    before = {instrument.ticker for instrument in master.at(date(2014, 1, 1))}
    after = {instrument.ticker for instrument in master.at(date(2020, 1, 1))}
    assert before == {"META", "OLD"}
    assert after == {"META"}


def test_at_filters_by_asset_class_and_venue() -> None:
    master = InstrumentMaster()
    master.add(meta())
    master.add(Instrument.crypto("binance", "BTC", "USDT"))
    crypto = master.at(date(2026, 1, 1), asset_class="crypto")
    assert [instrument.instrument_id for instrument in crypto] == ["cx_binance_BTC-USDT"]
    us = master.at(date(2026, 1, 1), venue="us")
    assert [instrument.instrument_id for instrument in us] == ["eq_us_META"]


def test_market_aliases_exclude_quote_differences() -> None:
    """BTC-USD and BTCUSDT are different instruments, not one ticker."""
    master = InstrumentMaster()
    master.add(Instrument.crypto("coinbase", "BTC", "USD"))
    master.add(Instrument.crypto("binance", "BTC", "USDT"))
    assert master.resolve("BTC-USD", venue="coinbase", as_of=date(2026, 1, 1)).venue == "coinbase"
    assert master.resolve("BTCUSDT", venue="binance", as_of=date(2026, 1, 1)).venue == "binance"
    with pytest.raises(InstrumentNotFound):
        master.resolve("BTC-USD", venue="binance", as_of=date(2026, 1, 1))
