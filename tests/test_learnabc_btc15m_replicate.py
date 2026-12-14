"""Offline tests for learnabc BTC 15m maker-rule replication."""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def replication() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts/learnabc_btc15m_replicate.py"
    spec = importlib.util.spec_from_file_location("learnabc_btc15m_replicate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def market(replication: ModuleType, winner: str = "Up") -> ModuleType:
    return replication.Market("cid", "btc-updown-15m-1000", 1000, winner, "up", "down")


def row(
    replication: ModuleType,
    ts: int,
    asset: str,
    price: float,
    size: float,
    side: str,
    ordinal: int = 0,
) -> ModuleType:
    return replication.Print(ts * 1000, ordinal, asset, price, size, side)


def test_same_token_sell_fills_only_after_order_arrival(replication: ModuleType) -> None:
    m = market(replication)
    prints = [
        row(replication, 399, "up", 0.44, 10, "SELL"),
        row(replication, 401, "up", 0.44, 10, "SELL"),
    ]
    assert replication.replay_market(m, prints[:1], lead_sec=600, queue_ahead=0) is None
    fill = replication.replay_market(m, prints, lead_sec=600, queue_ahead=0)
    assert fill is not None
    assert fill.side == "Up"
    assert fill.ts_ms == 401_000
    assert fill.pnl == pytest.approx(5.6)


def test_complementary_opposite_buy_fills_resting_bid(replication: ModuleType) -> None:
    m = market(replication, winner="Down")
    prints = [row(replication, 800, "down", 0.56, 10, "BUY")]
    fill = replication.replay_market(m, prints, lead_sec=300, queue_ahead=0)
    assert fill is not None
    assert fill.side == "Up"
    assert fill.outcome == 0
    assert fill.pnl == pytest.approx(-4.4)


def test_queue_ahead_requires_additional_eligible_volume(replication: ModuleType) -> None:
    m = market(replication)
    prints = [
        row(replication, 700, "up", 0.44, 100, "SELL", 0),
        row(replication, 701, "up", 0.44, 9, "SELL", 0),
        row(replication, 702, "up", 0.43, 1, "SELL", 0),
    ]
    fill = replication.replay_market(m, prints, lead_sec=300, queue_ahead=100)
    assert fill is not None
    assert fill.ts_ms == 702_000


def test_first_filled_side_cancels_the_other_direction(replication: ModuleType) -> None:
    m = market(replication)
    prints = [
        row(replication, 700, "up", 0.44, 10, "SELL", 0),
        row(replication, 701, "down", 0.44, 10, "SELL", 0),
    ]
    fill = replication.replay_market(m, prints, lead_sec=300, queue_ahead=0)
    assert fill is not None
    assert fill.side == "Up"
    assert fill.ts_ms == 700_000


def test_post_open_print_cannot_fill_preopen_order(replication: ModuleType) -> None:
    m = market(replication)
    prints = [row(replication, 1000, "up", 0.44, 1000, "SELL")]
    assert replication.replay_market(m, prints, lead_sec=300, queue_ahead=0) is None


def test_incomplete_chunk_is_refetched_and_complete_chunk_is_cached(
    replication: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunk = tmp_path / "raw/2026-01-01_00"
    chunk.mkdir(parents=True)
    (chunk / "prints.csv").write_text("partial")
    (chunk / "metadata.json").write_text(json.dumps({"missing_urls": ["failed-hour"]}))
    calls = []

    def no_rows(sql: str) -> list[dict[str, str]]:
        calls.append(sql)
        return []

    monkeypatch.setattr(replication, "_duckdb_rows", no_rows)
    day = datetime(2026, 1, 1, tzinfo=UTC)
    replication._fetch_chunk([market(replication)], day, 0, tmp_path)
    assert calls
    metadata = json.loads((chunk / "metadata.json").read_text())
    assert metadata == {"rows": 0, "missing_urls": []}
    calls.clear()
    assert replication._fetch_chunk([market(replication)], day, 0, tmp_path).endswith("cached")
    assert not calls


def test_metrics_uses_fill_prices_and_sizes(replication: ModuleType) -> None:
    fill = replication.Fill(300, 0, 1000, "cid", "Up", 999_000, 0.5, 20, 1, 10)
    metrics = replication._metrics([fill], 1)
    assert metrics["cost_usdc"] == pytest.approx(10)
    assert metrics["roi_pct"] == pytest.approx(100)


def test_actual_comparison_filters_price_time_and_total_size(
    replication: ModuleType, tmp_path: Path
) -> None:
    activity = tmp_path / "activity.json"
    rows = [
        {"price": 0.44, "size": 10, "timestamp": 700, "outcome": "Up"},
        {"price": 0.44, "size": 20, "timestamp": 700, "outcome": "Down"},
        {"price": 0.42, "size": 10, "timestamp": 700, "outcome": "Up"},
        {"price": 0.44, "size": 10, "timestamp": 100, "outcome": "Up"},
    ]
    for item in rows:
        item.update(
            type="TRADE",
            side="BUY",
            slug="btc-updown-15m-1000",
            usdc_size=item["price"] * item["size"],
        )
    activity.write_text(json.dumps(rows))
    exact = replication._actual_fills(
        activity, [market(replication)], price=0.44, max_lead_sec=600, exact_shares=10
    )
    assert exact[1000]["sides"] == {"Up"}
    assert exact[1000]["cost"] == pytest.approx(4.4)
    all_44c = replication._actual_fills(
        activity, [market(replication)], price=0.44, max_lead_sec=600
    )
    assert all_44c[1000]["sides"] == {"Up", "Down"}
