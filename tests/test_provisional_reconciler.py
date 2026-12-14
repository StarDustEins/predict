"""Tests for delayed InstrumentClose subscription retention and CLOB provisional reconciliation."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

from nautilus_trader.model import InstrumentCloseType, InstrumentId, Price

from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.service import MultiStrategyRuntime
from poly_mm.state_machine import WindowStateMachine
from poly_mm.storage import TradeStore
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

NS = 1_000_000_000


def test_prune_expired_windows_keeps_instrument_close_until_resolved_or_ttl() -> None:
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=StrategyParams(),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    unsub_quotes: list[InstrumentId] = []
    unsub_closes: list[InstrumentId] = []
    object.__setattr__(strat, "_safe_unsubscribe_quotes", lambda i: unsub_quotes.append(i))
    object.__setattr__(
        strat, "_safe_unsubscribe_instrument_close", lambda i: unsub_closes.append(i)
    )
    object.__setattr__(strat, "_safe_cancel_all_orders", lambda _i: None)
    object.__setattr__(strat, "_settle_window", lambda _c, _t: None)

    start_ns = 1_765_000_200 * NS
    end_ns = start_ns + 300 * NS
    up_id = InstrumentId.from_str("UP1.POLYMARKET")
    dn_id = InstrumentId.from_str("DN1.POLYMARKET")
    sm = WindowStateMachine("0xwin1", start_ns, end_ns, strat.params)
    ctx = _WindowContext(
        condition_id="0xwin1",
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        sm=sm,
    )
    strat._windows["0xwin1"] = ctx
    strat._inst_to_window[up_id] = ("0xwin1", "Up")
    strat._inst_to_window[dn_id] = ("0xwin1", "Down")
    strat._settled_inst_map[up_id] = ("0xwin1", "Up")
    strat._settled_inst_map[dn_id] = ("0xwin1", "Down")

    # At window_end + 10s, quotes unsubscribe immediately, but InstrumentClose MUST stay alive!
    strat._prune_expired_windows(end_ns + 10 * NS)
    assert set(unsub_quotes) == {up_id, dn_id}
    assert unsub_closes == []
    assert "0xwin1" in strat._pending_close_subs

    # Once InstrumentClose arrives later (e.g., +90s), it reconciles and unsubscribes cleanly.
    reconciled: list[tuple[str, str, str]] = []
    object.__setattr__(
        strat,
        "_reconcile_onchain_winner",
        lambda cid, w, source: reconciled.append((cid, w, source)),
    )
    close_ev = SimpleNamespace(
        instrument_id=up_id,
        close_price=Price(1.0, 2),
        close_type=InstrumentCloseType.CONTRACT_EXPIRED,
    )
    strat.on_instrument_close(close_ev)
    assert reconciled == [("0xwin1", "Up", "onchain_instrument_close")]
    assert set(unsub_closes) == {up_id, dn_id}
    assert "0xwin1" not in strat._pending_close_subs


def test_prune_expired_windows_unsubscribes_pending_close_after_15m_ttl() -> None:
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=StrategyParams(),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    unsub_closes: list[InstrumentId] = []
    object.__setattr__(
        strat, "_safe_unsubscribe_instrument_close", lambda i: unsub_closes.append(i)
    )
    up_id = InstrumentId.from_str("UP2.POLYMARKET")
    dn_id = InstrumentId.from_str("DN2.POLYMARKET")
    end_ns = 1_765_000_500 * NS
    strat._pending_close_subs["0xwin2"] = (end_ns, up_id, dn_id)

    # Before 15m TTL -> still subscribed
    strat._prune_expired_windows(end_ns + 10 * 60 * NS)
    assert unsub_closes == []
    # At 15m TTL -> cleaned up
    strat._prune_expired_windows(end_ns + 15 * 60 * NS)
    assert set(unsub_closes) == {up_id, dn_id}
    assert "0xwin2" not in strat._pending_close_subs


def test_runtime_reconcile_provisional_settlements_promotes_slots(monkeypatch) -> None:
    strat = MagicMock()
    slot = SimpleNamespace(strategy=strat, strategy_id="POLY-TEST", mode="paper")
    rt = MultiStrategyRuntime.__new__(MultiStrategyRuntime)
    rt.slots = [slot]  # type: ignore[assignment]
    rt.credentials = SimpleNamespace(polymarket_proxy_url=None)
    rt._effective_dsn = lambda: "postgresql://dummy"  # type: ignore[method-assign]

    monkeypatch.setattr(
        TradeStore,
        "query_provisional_condition_ids",
        staticmethod(lambda dsn, min_age_sec=90.0, limit=20: ["0xabc", "0xdef"]),
    )
    monkeypatch.setattr(
        TradeStore,
        "query_provisional_rows_for_condition",
        staticmethod(lambda dsn, cid: [("PAPER", "OLD-INACTIVE")] if cid == "0xabc" else []),
    )
    reconciled_inactive: list[tuple[str, str, str, str]] = []
    monkeypatch.setattr(
        TradeStore,
        "reconcile_live_window_settlement",
        staticmethod(
            lambda dsn, **kw: (
                reconciled_inactive.append(
                    (kw["mode"], kw["strategy_id"], kw["condition_id"], kw["winner"])
                )
                or {"changed": False}
            )
        ),
    )

    def _fake_fetch(cid: str):
        return "Up" if cid == "0xabc" else None

    cnt = asyncio.run(rt.reconcile_provisional_settlements_once(fetch_winner_fn=_fake_fetch))
    assert cnt == 2
    strat._reconcile_onchain_winner.assert_called_once_with(
        "0xabc",
        "Up",
        source="onchain_clob_resolved",
    )
    assert reconciled_inactive == [("PAPER", "OLD-INACTIVE", "0xabc", "Up")]


def test_paper_cards_sort_strategies_by_pnl_descending() -> None:
    from poly_mm.telegram import format_paper_monitors_card, format_service_lifecycle_alert

    items = [
        {
            "id": "P-NEG",
            "label": "Loser",
            "symbol": "BTC",
            "interval_mins": 15,
            "mode": "PAPER",
            "wins": 2,
            "losses": 5,
            "pnl": -10.2,
        },
        {
            "id": "P-TOP",
            "label": "Winner",
            "symbol": "BTC",
            "interval_mins": 5,
            "mode": "PAPER",
            "wins": 20,
            "losses": 10,
            "pnl": 93.8,
        },
        {
            "id": "P-MID",
            "label": "Mid",
            "symbol": "BTC",
            "interval_mins": 15,
            "mode": "PAPER",
            "wins": 8,
            "losses": 4,
            "pnl": 13.5,
        },
    ]
    paper_card = format_paper_monitors_card(time_bj="12-12 09:20:00", paper_strategies=items)
    assert paper_card.index("Winner") < paper_card.index("Mid") < paper_card.index("Loser")

    mixed = [
        {
            "id": "L-1",
            "label": "Live1",
            "symbol": "BTC",
            "interval_mins": 60,
            "mode": "LIVE",
            "wins": 4,
            "losses": 1,
            "pnl": 5.0,
        },
        *items,
    ]
    summary_card = format_service_lifecycle_alert(
        mode="LIVE",
        event="SUMMARY",
        time_bj="12-12 09:20:00",
        service_name="svc",
        strategies=mixed,
    )
    assert summary_card.index("Winner") < summary_card.index("Mid") < summary_card.index("Loser")
