"""Feature order is the contract; reordering is never silently accepted."""

from __future__ import annotations

import pytest

from upwell.domain.core.errors import ContractError
from upwell.domain.models.contract import FeatureContract


def test_matching_order_passes() -> None:
    contract = FeatureContract(names=("open", "high", "low", "volume"))
    contract.validate(["instrument_id", "open", "high", "low", "close", "volume"])
    contract.validate(["open", "high", "low", "volume", "ts"])


def test_reordered_features_fail_loudly() -> None:
    contract = FeatureContract(names=("open", "high", "low", "volume"))
    with pytest.raises(ContractError, match="reordering"):
        contract.validate(["volume", "low", "high", "open"])


def test_missing_feature_fails() -> None:
    contract = FeatureContract(names=("open", "high", "volume"))
    with pytest.raises(ContractError):
        contract.validate(["open", "high"])


def test_contract_round_trips() -> None:
    contract = FeatureContract(
        names=("a", "b"), dtypes={"a": "float32", "b": "float64"}, transform="none"
    )
    restored = FeatureContract.from_dict(contract.to_dict())
    assert restored == contract
