"""Tests for UTC session blackout, 60-180s entry cutoff, and live RTT circuit breaker."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from nautilus_trader.model import ClientOrderId, InstrumentId

from btc5m_buyonly.config import BuyOnlyMMConfig, StrategyParams, load_params
from btc5m_buyonly.state_machine import (
    BookTop,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    WindowStateMachine,
)
from btc5m_buyonly.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

NS = 1_000_000_000
MS = 1_000_000
CONFIG_AB3 = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "btc_5m_dec6am_v42_clean_ab3.json"
)


def _utc_ns(hour: int, minute: int = 0) -> int:
    dt = datetime(2026, 12, 12, hour, minute, 0, tzinfo=UTC)
    return int(dt.timestamp()) * NS


def _make_sm(start_ns: int, **overrides) -> WindowStateMachine:
    params = load_params(CONFIG_AB3).model_copy(
        update={
            "spot_shock_pre_submit_guard": False,
            "min_sigma_1m_bps": 20.0,
            **overrides,
        }
    )
    sm = WindowStateMachine("0xtest_session", start_ns, start_ns + 300 * NS, params)
    for sec in range(-60, 0, 5):
        sm.on_spot_tick(98_000.0, start_ns + sec * NS)
    return sm


def test_clean_ab3_config_loads_and_validates_hours() -> None:
    p = load_params(CONFIG_AB3)
    assert p.blocked_utc_hours == (13, 14, 15, 16, 21, 22, 23)
    assert p.min_open_sec == pytest.approx(60.0)
    assert p.entry_cutoff_sec == pytest.approx(120.0)
    assert p.entry_cutoff_pct == pytest.approx(0.6)
    assert p.max_entry_elapsed_sec(300.0) == pytest.approx(180.0)
    assert p.rtt_guard_max_median_ms == pytest.approx(450.0)
    assert p.rtt_guard_window == 5
    assert p.rtt_guard_pause_sec == pytest.approx(600.0)

    # Dedup & sort
    p2 = StrategyParams(blocked_utc_hours=[16, 13, 13, 14])
    assert p2.blocked_utc_hours == (13, 14, 16)

    with pytest.raises(ValueError, match="out of range"):
        StrategyParams(blocked_utc_hours=[24])
    with pytest.raises(ValueError, match="ints in 0..23"):
        StrategyParams(blocked_utc_hours=[True])  # type: ignore[list-item]


def test_blocked_utc_hours_blocks_build_but_preserves_tp_and_hard_sl() -> None:
    # 13:00 UTC (21:00 BJ) is blocked in clean_ab3
    start_blocked = _utc_ns(13, 0)
    sm = _make_sm(start_blocked)
    ts = start_blocked + 70 * NS
    sm.on_spot_tick(98_200.0, ts)
    up = BookTop(bid=0.65, ask=0.66, bid_size=100.0, ask_size=100.0)
    dn = BookTop(bid=0.34, ask=0.35, bid_size=100.0, ask_size=100.0)
    acts = sm.on_book_update(ts, up, dn)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts)
    assert sm.blocked_by_reason.get("blocked_utc_hour", 0) >= 1

    # Existing Up inventory MUST still get TP_LOCK during a blocked hour
    sm.on_fill("Up", 5.0, 0.65, False, ts, client_order_id="seed-1", intent=OrderIntent.BUILD)
    up_win = BookTop(bid=0.96, ask=0.97, bid_size=100.0, ask_size=100.0)
    dn_tp = BookTop(bid=0.03, ask=0.04, bid_size=100.0, ask_size=100.0)
    acts_tp = sm.on_book_update(ts + 5 * NS, up_win, dn_tp)
    tp_bids = [
        a for a in acts_tp if isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.TP_LOCK
    ]
    assert len(tp_bids) == 1 and tp_bids[0].outcome == "Down"

    # Existing Up inventory MUST still get HARD_SL during a blocked hour
    sm2 = _make_sm(start_blocked, hard_sl_confirm_sec=0.0)
    sm2.on_spot_tick(98_200.0, ts)
    sm2.on_fill("Up", 5.0, 0.65, False, ts, client_order_id="seed-2", intent=OrderIntent.BUILD)
    sm2.on_spot_tick(97_600.0, ts + 10 * NS)
    up_lose = BookTop(bid=0.20, ask=0.22, bid_size=100.0, ask_size=100.0)
    dn_sl = BookTop(bid=0.77, ask=0.78, bid_size=100.0, ask_size=100.0)
    acts_sl = sm2.on_book_update(ts + 10 * NS, up_lose, dn_sl)
    sl_takers = [
        a for a in acts_sl if isinstance(a, PlaceTakerBuy) and a.intent == OrderIntent.HARD_SL
    ]
    assert len(sl_takers) == 1 and sl_takers[0].outcome == "Down"


def test_allowed_utc_hour_and_60_180s_cutoff() -> None:
    # 00:00 UTC (08:00 BJ) is allowed in clean_ab3
    start_ok = _utc_ns(0, 0)
    sm = _make_sm(start_ok)
    up = BookTop(bid=0.65, ask=0.66, bid_size=100.0, ask_size=100.0)
    dn = BookTop(bid=0.34, ask=0.35, bid_size=100.0, ask_size=100.0)

    # t=170s allowed
    ts_170 = start_ok + 170 * NS
    sm.on_spot_tick(98_200.0, ts_170)
    acts_170 = sm.on_book_update(ts_170, up, dn)
    bids_170 = [a for a in acts_170 if isinstance(a, PlaceMakerBid)]
    assert len(bids_170) == 1 and bids_170[0].outcome == "Up"

    # t=180s blocked by entry_cutoff
    ts_180 = start_ok + 180 * NS
    sm.on_spot_tick(98_200.0, ts_180)
    acts_180 = sm.on_book_update(ts_180, up, dn)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts_180)
    assert sm.blocked_by_reason.get("entry_cutoff", 0) >= 1


def test_rtt_circuit_breaker_trips_cancels_build_preserves_exits_and_recovers() -> None:
    params = load_params(CONFIG_AB3).model_copy(
        update={
            "rtt_guard_max_median_ms": 450.0,
            "rtt_guard_window": 5,
            "rtt_guard_pause_sec": 600.0,
        }
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=params,
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)

    start_ns = _utc_ns(0, 0)
    up_id = InstrumentId.from_str("UP.POLYMARKET")
    dn_id = InstrumentId.from_str("DN.POLYMARKET")
    sm = _make_sm(start_ns)
    ctx = _WindowContext(
        condition_id="0xrtt",
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        sm=sm,
    )
    strat._windows["0xrtt"] = ctx

    # Capture submitted & canceled orders without needing a live Nautilus kernel
    submitted: list[tuple[str, str]] = []
    canceled: list[str] = []

    class _DummyOrderFactory:
        def __init__(self) -> None:
            self._n = 0

        def limit(self, **kwargs):
            self._n += 1
            cid = ClientOrderId(f"O-RTT-{self._n}")
            return SimpleNamespace(client_order_id=cid, tags=kwargs.get("tags", []))

    strat._dummy_factory = _DummyOrderFactory()  # keep ref
    object.__setattr__(
        strat,
        "submit_order",
        lambda o: submitted.append((o.client_order_id.value, o.tags[0])),
    )
    object.__setattr__(strat, "cancel_order", lambda cid: canceled.append(cid.value))
    object.__setattr__(strat, "_free_collateral", lambda: 100.0)
    # Override order_factory via monkeypatch on instance dict not possible on PyO3 class;
    # instead test _record_rtt_sample + _execute_actions directly with patched _make_*?
    # Better: use strat._order_submit_ts_ns + on_order_accepted / on_order_canceled directly!

    # Seed a resting BUILD order on sm
    t0 = start_ns + 70 * NS
    sm.on_order_acked("O-BUILD-1", "Up", 0.65, 5.0, OrderIntent.BUILD, t0)
    strat._order_to_window["O-BUILD-1"] = ("0xrtt", OrderIntent.BUILD)

    # 5 healthy accept RTT samples (250ms..310ms) -> must NOT trip
    for idx, rtt in enumerate((250, 270, 290, 300, 310)):
        cid = f"O-OK-{idx}"
        sub_t = t0 + idx * 1000 * MS
        strat._order_submit_ts_ns[cid] = sub_t
        ev = SimpleNamespace(
            client_order_id=ClientOrderId(cid),
            instrument_id=up_id,
            ts_event=sub_t + rtt * MS,
        )
        strat.on_order_accepted(ev)
    assert strat._rtt_pause_trips == 0
    assert strat._rtt_pause_until_ns == 0
    assert canceled == []

    # 5 degraded RTT samples (median 550ms > 450ms) -> MUST trip and cancel resting BUILD
    t_bad = t0 + 10 * NS
    for idx, rtt in enumerate((480, 520, 550, 620, 900)):
        cid = f"O-BAD-{idx}"
        sub_t = t_bad + idx * 1000 * MS
        strat._order_submit_ts_ns[cid] = sub_t
        ev = SimpleNamespace(
            client_order_id=ClientOrderId(cid),
            instrument_id=up_id,
            ts_event=sub_t + rtt * MS,
        )
        strat.on_order_accepted(ev)

    assert strat._rtt_pause_trips == 1
    assert strat._rtt_pause_until_ns > t_bad
    assert "O-BUILD-1" in canceled
    assert len(strat._rtt_samples_ms) == 0  # cleared for fresh post-pause sampling

    # During pause, BUILD action is blocked with circuit_breaker_rtt
    pause_mid_ns = strat._rtt_pause_until_ns - 60 * NS
    strat._execute_actions(
        ctx,
        [PlaceMakerBid(outcome="Up", price=0.65, size=5.0, intent=OrderIntent.BUILD)],
        pause_mid_ns,
    )
    assert sm.blocked_by_reason.get("circuit_breaker_rtt", 0) == 1
    assert submitted == []

    # After pause expires, a single healthy RTT sample must NOT re-trip, and pause is inactive
    after_pause_ns = strat._rtt_pause_until_ns + 5 * NS
    strat._order_submit_ts_ns["O-POST-1"] = after_pause_ns
    strat.on_order_accepted(
        SimpleNamespace(
            client_order_id=ClientOrderId("O-POST-1"),
            instrument_id=up_id,
            ts_event=after_pause_ns + 260 * MS,
        )
    )
    assert strat._rtt_pause_trips == 1
    assert strat.get_metrics()["rtt_paused"] is False
    assert strat.get_metrics()["rtt_p50_ms"] == pytest.approx(260.0)
