"""Offline unit tests for learnabc BTC 15m T-90s waterfall ladder replication."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def ladder() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts/learnabc_btc15m_ladder.py"
    spec = importlib.util.spec_from_file_location("learnabc_btc15m_ladder", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def replication(ladder: ModuleType) -> ModuleType:
    return ladder.load_replication()


def make_market(replication: ModuleType, winner: str = "Up", ws: int = 2000) -> ModuleType:
    return replication.Market("cid", f"btc-updown-15m-{ws}", ws, winner, "up", "down")


def make_print(
    replication: ModuleType,
    ts: int,
    asset: str,
    price: float,
    size: float,
    side: str,
    ordinal: int = 0,
) -> ModuleType:
    return replication.Print(ts * 1000, ordinal, asset, price, size, side)


def test_hard_cancel_at_t_minus_90_blocks_late_prints(
    ladder: ModuleType, replication: ModuleType
) -> None:
    m = make_market(replication, winner="Up", ws=2000)
    # T-90s is ts=1910; prints at 1910 and 1990 must NOT fill.
    late = [
        make_print(replication, 1910, "up", 0.40, 500, "SELL"),
        make_print(replication, 1990, "up", 0.36, 500, "SELL"),
    ]
    assert ladder.replay_market_ladder(m, late, cancel_lead_sec=90, queue_ahead=0) == []

    # Print at ts=1909 (T-91s) MUST fill.
    early = [make_print(replication, 1909, "up", 0.44, 10, "SELL")]
    fills = ladder.replay_market_ladder(m, early, cancel_lead_sec=90, queue_ahead=0)
    assert len(fills) == 1
    assert fills[0].rung == 0.44
    assert fills[0].lead_sec == pytest.approx(91.0)


def test_strict_price_through_fills_without_queue_and_ignores_exact_touch(
    ladder: ModuleType, replication: ModuleType
) -> None:
    m = make_market(replication, winner="Up", ws=2000)
    # Exact touch at 0.44 (even 10,000 shares) must NOT fill under price_through_only=True.
    touch = [make_print(replication, 1500, "up", 0.44, 10_000, "SELL")]
    assert (
        ladder.replay_market_ladder(m, touch, levels=(0.44, 0.42), price_through_only=True) == []
    )

    # Opposite-token BUY at 0.57 == effective Up SELL at 0.43 -> strictly below 0.44,
    # so 0.44 fills (price-time priority) while 0.42 does NOT fill.
    through = [make_print(replication, 1500, "down", 0.57, 1, "BUY")]
    fills = ladder.replay_market_ladder(m, through, levels=(0.44, 0.42), price_through_only=True)
    assert [f.rung for f in fills] == [0.44]
    assert fills[0].side == "Up"
    assert fills[0].pnl == pytest.approx(5.6)


def test_exact_price_volume_does_not_double_count_lower_rungs(
    ladder: ModuleType, replication: ModuleType
) -> None:
    m = make_market(replication, winner="Down", ws=2000)
    prints = [
        make_print(replication, 1500, "up", 0.44, 500, "SELL", 0),
        make_print(replication, 1501, "up", 0.42, 50, "SELL", 1),
    ]
    # 0.44 fills (both by 500 >= 110 AND by price-through at 0.42);
    # 0.42 ONLY saw 50 shares at 0.42 (< queue 100 + 10), so it must NOT fill!
    fills = ladder.replay_market_ladder(
        m, prints, levels=(0.44, 0.42), queue_ahead=100, price_through_only=False
    )
    assert [f.rung for f in fills] == [0.44]


def test_deep_sweep_fills_all_passed_rungs_and_applies_queue_at_terminal_rung(
    ladder: ModuleType, replication: ModuleType
) -> None:
    m = make_market(replication, winner="Up", ws=2000)
    # Single sweep down to 0.38 of 50 shares with queue_ahead=100:
    # 0.44, 0.42, 0.40 all strictly passed -> guaranteed fills.
    # 0.38 only saw 50 < 110 -> not filled. 0.36 untouched -> not filled.
    prints = [make_print(replication, 1600, "up", 0.38, 50, "SELL")]
    fills = ladder.replay_market_ladder(m, prints, queue_ahead=100, price_through_only=False)
    assert [f.rung for f in fills] == [0.44, 0.42, 0.40]


def test_cancel_opposite_side_vs_keep_both_sides(
    ladder: ModuleType, replication: ModuleType
) -> None:
    m = make_market(replication, winner="Up", ws=2000)
    prints = [
        make_print(replication, 1400, "up", 0.43, 10, "SELL", 0),
        make_print(replication, 1500, "down", 0.43, 10, "SELL", 1),
    ]
    locked = ladder.replay_market_ladder(
        m, prints, levels=(0.44,), cancel_opposite_on_fill=True, price_through_only=True
    )
    assert [f.side for f in locked] == ["Up"]

    both = ladder.replay_market_ladder(
        m, prints, levels=(0.44,), cancel_opposite_on_fill=False, price_through_only=True
    )
    assert [f.side for f in both] == ["Up", "Down"]
