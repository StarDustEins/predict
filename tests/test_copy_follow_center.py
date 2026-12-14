"""Copy-follow books share the strategy-center card and ledger without a window engine."""

from __future__ import annotations

import pytest

from poly_mm.copy_follow.notify import format_fill
from poly_mm.ledger_book import (
    STRATEGY_ID,
    SYMBOL,
    CenterWriter,
    CopyFill,
    apply_book,
    book_key,
)
from poly_mm.service import ServiceManifest


def test_average_cost_buy_then_sell_realizes_pnl() -> None:
    bought = apply_book(
        shares=0,
        cost_usdc=0,
        realized_pnl=0,
        bought_usdc=0,
        side="BUY",
        delta=10,
        price=0.50,
    )
    added = apply_book(
        shares=bought.shares,
        cost_usdc=bought.cost_usdc,
        realized_pnl=bought.realized_pnl,
        bought_usdc=bought.bought_usdc,
        side="BUY",
        delta=10,
        price=0.70,
    )
    assert added.shares == 20
    assert added.cost_usdc == 12
    sold = apply_book(
        shares=added.shares,
        cost_usdc=added.cost_usdc,
        realized_pnl=added.realized_pnl,
        bought_usdc=added.bought_usdc,
        side="SELL",
        delta=10,
        price=0.80,
    )
    assert sold.shares == 10
    assert sold.cost_usdc == pytest.approx(6)
    assert sold.realized_delta == pytest.approx(2)
    assert sold.realized_pnl == pytest.approx(2)
    assert sold.bought_usdc == pytest.approx(12)


def test_copy_fill_uses_the_shared_card() -> None:
    text = format_fill(
        alias="hobits",
        side="SELL",
        delta=1.5,
        price=0.40,
        matched=1.5,
        shares=10,
        order_id="oid",
        outcome="Yes",
        title="Fed decision",
    )
    assert text.startswith("⚡ 实盘平仓")
    assert "🧩 跟单 · hobits" in text
    assert "🎯 Fed decision · 卖Yes" in text
    assert "BTC" not in text
    assert "$0.60" in text


def test_center_writer_inserts_a_fill_and_upserts_a_sell() -> None:
    class _Conn:
        def __init__(self) -> None:
            self.calls: list[tuple[str, tuple]] = []

        def execute(self, sql, params):
            self.calls.append((sql, params))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    seen: list[_Conn] = []

    def _connect(_dsn, **_kwargs):
        conn = _Conn()
        seen.append(conn)
        return conn

    writer = CenterWriter("postgresql://secret@db/poly", connect=_connect)
    buy = CopyFill(
        alias="ndb1",
        side="BUY",
        delta=5,
        price=0.40,
        matched=5,
        shares=5,
        order_id="oid-buy",
        condition_id="cond",
        token_id="tok",
        outcome="Yes",
        title="Election",
    )
    writer.write(buy)
    assert len(seen[0].calls) == 1
    sql, params = seen[0].calls[0]
    assert "INSERT INTO fills" in sql
    assert params[2] == "LIVE"
    assert params[3] == STRATEGY_ID
    assert params[4] == SYMBOL
    assert params[5] == 0
    assert "secret" not in sql

    sell = CopyFill(
        alias="ndb1",
        side="SELL",
        delta=5,
        price=0.55,
        matched=5,
        shares=5,
        order_id="oid-sell",
        condition_id="cond",
        token_id="tok",
        outcome="Yes",
        realized_pnl=0.75,
        bought_usdc=2.0,
        position_shares=0,
    )
    writer.write(sell)
    assert len(seen[1].calls) == 2
    window_sql, window_params = seen[1].calls[1]
    assert "INSERT INTO window_results" in window_sql
    assert book_key("ndb1", "tok") in window_params
    assert 0.75 in window_params


def test_manifest_accepts_a_ledger_book_without_building_it() -> None:
    manifest = ServiceManifest.model_validate(
        {
            "strategies": [{"config": "config/research/btc_1h_har_mr_taker.json"}],
            "ledger_strategies": [
                {"id": "copy-follow", "label": "跟单", "mode": "live", "interval_mins": 0}
            ],
        }
    )
    assert [book.id for book in manifest.enabled_ledger_strategies] == ["copy-follow"]
    assert manifest.enabled_ledger_strategies[0].symbol == "COPY"
    assert len(manifest.strategies) == 1
