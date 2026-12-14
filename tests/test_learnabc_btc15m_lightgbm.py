"""Offline causality and selection tests for the LightGBM replication filter."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def load_module(name: str) -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def replication() -> ModuleType:
    return load_module("learnabc_btc15m_replicate")


@pytest.fixture
def lightgbm_replication() -> ModuleType:
    return load_module("learnabc_btc15m_lightgbm")


def market(replication: ModuleType) -> ModuleType:
    return replication.Market("cid", "btc-updown-15m-1000", 1000, "Up", "up", "down")


def row(
    replication: ModuleType, ts: int, asset: str, price: float, size: float, side: str
) -> ModuleType:
    return replication.Print(ts * 1000, 0, asset, price, size, side)


def test_features_strictly_exclude_arrival_and_future_prints(
    replication: ModuleType, lightgbm_replication: ModuleType
) -> None:
    prints = [
        row(replication, 699, "up", 0.5, 10, "BUY"),
        row(replication, 700, "up", 0.01, 1000, "SELL"),
        row(replication, 701, "up", 0.99, 1000, "BUY"),
    ]
    features = lightgbm_replication.causal_features(market(replication), "Up", prints)
    assert features["gross_600"] == pytest.approx(10)
    assert features["vwap_600"] == pytest.approx(0.5)
    assert features["last_age_sec"] == pytest.approx(1)
    assert features["last_equivalent_price"] == pytest.approx(0.5)


def test_opposite_token_sell_is_positive_candidate_flow(
    replication: ModuleType, lightgbm_replication: ModuleType
) -> None:
    prints = [row(replication, 600, "down", 0.4, 20, "SELL")]
    features = lightgbm_replication.causal_features(market(replication), "Up", prints)
    assert features["gross_600"] == pytest.approx(20)
    assert features["imbalance_600"] == pytest.approx(1)
    assert features["vwap_600"] == pytest.approx(0.6)


def test_independent_fill_labels_do_not_cancel_the_other_side(
    replication: ModuleType, lightgbm_replication: ModuleType
) -> None:
    prints = [
        row(replication, 800, "up", 0.44, 110, "SELL"),
        row(replication, 801, "down", 0.44, 110, "SELL"),
    ]
    candidates = lightgbm_replication.build_candidates(
        replication, [market(replication)], {"cid": prints}
    )
    assert {row.side: row.fill for row in candidates} == {"Up": 1, "Down": 1}


def scored(
    lightgbm_replication: ModuleType,
    side: str,
    p_fill: float,
    p_win: float,
    *,
    ws: int = 1000,
    cid: str = "cid",
    win: int = 1,
) -> ModuleType:
    candidate = lightgbm_replication.Candidate(
        ws, cid, side, 1, win, 5.6 if win else -4.4, {}
    )
    return lightgbm_replication.ScoredCandidate(candidate, "validation", p_fill, p_win)


def test_selection_uses_thresholds_and_only_one_side_per_market(
    lightgbm_replication: ModuleType,
) -> None:
    rows = [
        scored(lightgbm_replication, "Up", 0.9, 0.50),
        scored(lightgbm_replication, "Down", 0.8, 0.49, win=0),
        scored(lightgbm_replication, "Up", 0.9, 0.43, ws=2000, cid="other"),
    ]
    selected = lightgbm_replication.select_signals(rows, min_fill=0.4, min_win=0.44)
    assert len(selected) == 1
    assert selected[0].candidate.side == "Up"
    assert lightgbm_replication.metrics(selected)["pnl_usdc"] == pytest.approx(5.6)
