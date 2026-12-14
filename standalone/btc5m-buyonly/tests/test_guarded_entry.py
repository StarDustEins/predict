"""Guarded BUILD signals, paper isolation and delayed feedback."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from nautilus_trader.model import ClientOrderId, InstrumentId
from typer.testing import CliRunner

from btc5m_buyonly.cli import app
from btc5m_buyonly.config import BuyOnlyMMConfig, load_params
from btc5m_buyonly.paper import PaperBuyOnlyMMStrategy
from btc5m_buyonly.state_machine import (
    BookTop,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    WindowStateMachine,
)
from btc5m_buyonly.strategy import _EntryWatch, _WindowContext

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "btc_5m_ab4_paper.json"
AB5 = CONFIG.with_name("btc_5m_ab5_paper.json")
MS = 1_000_000
NS = 1000 * MS
T = 70 * NS
UP = BookTop(0.65, 0.66, 100, 100)
DN = BookTop(0.34, 0.35, 100, 100)


def window(route="ioc_hold"):
    p = load_params(AB5 if route == "ioc_stop" else CONFIG)
    p.entry_guard.route = route
    sm = WindowStateMachine("test", 0, 300 * NS, p)
    sm.set_spot_open(100000)
    for sec in range(0, 60):
        sm.on_spot_tick(100000, sec * NS)
    sm.on_spot_tick(100150, T)
    return sm


@pytest.mark.parametrize("config", [CONFIG, AB5])
def test_live_cli_refuses_experimental_route(config):
    result = CliRunner().invoke(app, ["live", "--config", str(config)])
    assert result.exit_code == 1 and "paper-only" in result.output


def test_confirm_reset_and_partial_ioc_no_retry_or_hedge():
    sm = window()
    assert not sm.on_book_update(T, UP, DN)
    assert not sm.on_book_update(T + 250 * MS, BookTop(0.6, 0.67), DN)
    assert not sm.on_book_update(T + 300 * MS, UP, DN)
    assert not sm.on_book_update(T + 599 * MS, UP, DN)
    assert sm.on_book_update(T + 600 * MS, UP, DN) == [
        PlaceTakerBuy("Up", 5, 0.67, OrderIntent.BUILD)
    ]
    sm.on_taker_submitted("entry", T + 600 * MS, 5)
    sm.on_fill(
        "Up",
        2,
        0.66,
        True,
        T + NS,
        client_order_id="entry",
        intent=OrderIntent.BUILD,
        order_closed=False,
    )
    sm.on_order_canceled("entry")
    assert sm.abs_net == 2
    assert not sm.on_book_update(T + 2 * NS, UP, DN)
    sm.on_spot_tick(99500, T + 10 * NS)
    for sec in (11, 16):
        assert not sm.on_book_update(T + sec * NS, BookTop(0.19, 0.20), BookTop(0.80, 0.81))


def test_ioc_limit_includes_fee_and_reject_does_not_rearm():
    sm = window()
    assert sm.ioc_entry_limit(0.65, 0.66, 0.68) is None
    assert sm.ioc_entry_limit(0.65, 0.66, 0.685) == 0.66
    assert sm.ioc_entry_limit(0.81, 0.82, 0.95) == 0.82
    assert sm.ioc_entry_limit(0.82, 0.83, 0.95) is None
    sm.on_book_update(T, UP, DN)
    assert sm.on_book_update(T + NS, UP, DN)
    sm.on_taker_submitted("denied", T + NS, 5)
    sm.on_order_canceled("denied")
    assert not sm.on_book_update(T + 2 * NS, UP, DN)
    assert not sm.on_book_update(T + 3 * NS, UP, DN)


def test_maker_ttl_cancel_no_requote_and_residual_reservation():
    sm = window("maker")
    sm.on_book_update(T, UP, DN)
    assert sm.on_book_update(T + NS, UP, DN) == [PlaceMakerBid("Up", 0.65, 5, OrderIntent.BUILD)]
    sm.on_order_acked("build", "Up", 0.65, 5, OrderIntent.BUILD, T + NS)
    assert sm.on_book_update(T + 4 * NS, UP, DN)[0].reason == "build_ttl"
    sm.on_order_canceled("build")
    assert not sm.on_book_update(T + 5 * NS, UP, DN)
    assert not sm.on_book_update(T + 6 * NS, UP, DN)
    sm.on_taker_submitted("hedge", T + 7 * NS, 5)
    sm.on_fill("Down", 4.99, 0.8, True, T + 8 * NS, client_order_id="hedge", order_closed=False)
    assert sm._is_taker_sl_inflight(T + 14 * NS)
    sm.on_order_canceled("hedge")
    assert not sm._is_taker_sl_inflight(T + 15 * NS)


@pytest.fixture
def paper(tmp_path):
    sm = window("maker")
    up, dn, spot = map(InstrumentId.from_str, ("UP.POLYMARKET", "DN.POLYMARKET", "BTCUSDT.BINANCE"))
    strat = PaperBuyOnlyMMStrategy(
        BuyOnlyMMConfig(spot_instrument_id=spot, params=sm.params), data_dir=tmp_path
    )
    ctx = _WindowContext("test", up, dn, sm)
    strat._windows["test"] = ctx
    strat._spot_ts_ns = ctx.up_ts_ns = ctx.down_ts_ns = T
    strat._order_to_window["entry"] = ("test", OrderIntent.BUILD)
    strat._unaccepted_cids.add("entry")
    strat._entry_watch = _EntryWatch("entry", "test", T)
    sm.on_order_acked("entry", "Up", 0.65, 5, OrderIntent.BUILD, T)
    sent = []
    object.__setattr__(strat, "cancel_order", lambda cid: sent.append(cid.value))
    yield strat, ctx, sent
    strat._store.close()


def event(ctx, ms):
    return SimpleNamespace(
        client_order_id=ClientOrderId("entry"),
        instrument_id=ctx.up_instrument_id,
        ts_event=T + ms * MS,
    )


def test_timeout_before_ack_flushes_once_and_never_unlocks_on_time(paper):
    strat, ctx, sent = paper
    strat.on_time_event(SimpleNamespace(name="entry_watch", ts_event=T + 1200 * MS))
    assert not sent
    assert strat._rtt_pause_trips == 1
    strat.on_order_accepted(event(ctx, 1400))
    assert sent == ["entry"]
    strat._check_entry(T + 700 * NS)
    assert strat._entry_watch and strat._rtt_pause_trips == 1
    strat.on_order_canceled(event(ctx, 700001))
    assert strat._entry_watch is None


def test_cancel_timeout_includes_pre_accept_queue(paper):
    strat, ctx, sent = paper
    strat._execute_actions(ctx, ctx.sm._cancel_active("resting_edge_lost"), T + 100 * MS)
    strat.on_order_accepted(event(ctx, 1000))
    assert sent == ["entry"]
    strat._check_entry(T + 2099 * MS)
    assert strat._rtt_pause_trips == 0
    strat.on_order_canceled(event(ctx, 2100))
    assert strat._rtt_pause_trips == 1


def test_stale_book_cancels_accepted_build_without_more_ticks(paper):
    strat, ctx, sent = paper
    strat.on_order_accepted(event(ctx, 200))
    strat._spot_ts_ns = ctx.up_ts_ns = T + 1501 * MS
    strat._check_entry(T + 1501 * MS)
    assert sent == ["entry"] and strat._cancel_reasons["entry"] == "feed_stale"


def test_ioc_acceptance_is_not_terminal_and_timeout_blocks_new_build(paper):
    strat, ctx, sent = paper
    strat.params.entry_guard.route = "ioc_hold"
    strat.on_order_accepted(event(ctx, 250))
    strat._check_entry(T + 1200 * MS)
    assert strat._rtt_pause_trips == 1
    assert not sent
    assert strat._entry_watch is not None
    strat.on_order_expired(event(ctx, 1500))
    assert strat._entry_watch is None
    record = json.loads(strat._events_path.read_text())
    assert record["event"] == "BUILD_TERMINAL" and record["status"] == "expired"
    assert record["accept_ms"] == 250 and record["terminal_ms"] == 1500
    assert record["timed_out"] is True
    strat._execute_actions(ctx, [PlaceTakerBuy("Up", 5, 0.67, OrderIntent.BUILD)], T + 1600 * MS)
    assert ctx.sm.blocked_by_reason["circuit_breaker_rtt"] == 1
    assert strat._orders_submitted == 0


def test_guard_does_not_disable_maker_hedge_after_entry():
    sm = window("maker")
    sm.on_order_acked("build", "Up", 0.65, 5, OrderIntent.BUILD, T)
    sm.on_fill("Up", 5, 0.65, False, T + NS, client_order_id="build", intent=OrderIntent.BUILD)
    actions = sm.on_book_update(T + 5 * NS, BookTop(0.96, 0.97), BookTop(0.03, 0.04))
    assert actions == [PlaceMakerBid("Down", 0.03, 5, OrderIntent.TP_LOCK)]


def filled_ab5(qty=5):
    sm = window("ioc_stop")
    assert not sm.on_book_update(T, UP, DN)
    assert sm.on_book_update(T + NS, UP, DN) == [PlaceTakerBuy("Up", 5, 0.67, OrderIntent.BUILD)]
    sm.on_taker_submitted("entry", T + NS, 5)
    sm.on_fill(
        "Up",
        qty,
        0.66,
        True,
        T + 2 * NS,
        client_order_id="entry",
        intent=OrderIntent.BUILD,
        fee=qty * 0.05 * 0.66 * 0.34,
    )
    return sm


def test_ab5_stop_needs_continuous_confirmation_and_never_retries():
    sm = filled_ab5()
    adverse = BookTop(0.24, 0.25, 100, 100), BookTop(0.75, 0.76, 100, 100)
    for sec in (3, 4, 5, 7, 8):
        assert not sm.on_book_update(T + sec * NS, *adverse)
    assert not sm.on_book_update(T + 9 * NS, UP, DN)
    for sec in (10, 11, 12):
        assert not sm.on_book_update(T + sec * NS, *adverse)
    assert sm.on_book_update(T + 13 * NS, *adverse) == [
        PlaceTakerBuy("Down", 5, 0.77, OrderIntent.HARD_SL)
    ]
    sm.on_taker_submitted("stop", T + 13 * NS, 5)
    sm.on_order_canceled("stop")
    for sec in range(14, 21):
        assert not sm.on_book_update(T + sec * NS, *adverse)


def test_ab5_no_rounding_up_partial_fill_to_hedge():
    sm = filled_ab5(4.99)
    for sec in range(3, 12):
        assert not sm.on_book_update(T + sec * NS, BookTop(0.19, 0.20), BookTop(0.80, 0.81))
    assert sm.abs_net == 4.99


AB6 = CONFIG.with_name("btc_5m_ab6_paper.json")


def test_ab6_is_paper_only_and_frozen():
    p = load_params(AB6)
    base = load_params(AB5)
    assert {k for k, v in base.model_dump().items() if p.model_dump()[k] != v} == {
        "entry_guard",
        "min_open_sec",
        "entry_cutoff_sec",
        "entry_cutoff_pct",
    }
    assert p.entry_guard.model_dump(exclude={"wait_for_liquidity"}) == base.entry_guard.model_dump(
        exclude={"wait_for_liquidity"}
    )
    assert p.entry_guard.wait_for_liquidity and not base.entry_guard.wait_for_liquidity
    result = CliRunner().invoke(app, ["live", "--config", str(AB6)])
    assert result.exit_code == 1 and "paper-only" in result.output


@pytest.mark.parametrize("cfg,can_wait", [(AB5, False), (AB6, True)])
def test_skip_empty_ask_and_fully_reconfirm_then_never_resubmit(cfg, can_wait):
    p = load_params(cfg)
    sm = WindowStateMachine("trial", 0, 300 * NS, p)
    sm.set_spot_open(100000)
    for sec in range(60):
        sm.on_spot_tick(100000, sec * NS)
    sm.on_spot_tick(100150, T)
    no_size = BookTop(UP.bid, UP.ask, 100, 0)
    assert not sm.on_book_update(T, no_size, DN)
    assert not sm.on_book_update(T + 300 * MS, no_size, DN)
    assert sm.blocked_by_reason["ioc_unmarketable"] == 1
    assert not sm.on_book_update(T + 301 * MS, UP, DN)
    assert not sm.on_book_update(T + 600 * MS, UP, DN)
    a = sm.on_book_update(T + 601 * MS, UP, DN)
    assert bool(a) == can_wait
    if can_wait:
        assert a == [PlaceTakerBuy("Up", 5, 0.67, OrderIntent.BUILD)]
        assert not sm.on_book_update(T + 602 * MS, UP, DN)
        sm.on_taker_submitted("build", T + 603 * MS, 5)
        sm.on_order_canceled("build")
    for sec in (1, 2, 3):
        assert not sm.on_book_update(T + sec * NS, UP, DN)


def test_ab6_diagnostics_exclude_preopen_and_postsubmit_and_count_staleness():
    sm = WindowStateMachine("trial", 0, 300 * NS, load_params(AB6))
    sm.set_spot_open(100000)
    trace = sm.entry_trace
    assert (trace.start, trace.end) == (12 * NS, 268 * NS)
    for sec in (0, 1, 11):
        sm.on_spot_tick(100000, sec * NS, UP, DN)
        trace.check_feed(sec * NS, 0, 0, 0)
    trace.check_feed(12 * NS, 12 * NS, 11 * NS, 10500 * MS)
    trace.check_feed(13 * NS, 13 * NS, 11 * NS, 0)
    for sec in (12, 13):
        sm.on_spot_tick(100000, sec * NS, BookTop(0.50, 0.60), DN)
    trace.submitted_ns = 14 * NS
    trace.check_feed(14 * NS, 0, 0, 0)
    sm.on_spot_tick(100000, 15 * NS, BookTop(0.50, 0.60), DN)
    report = trace.summary(sm, True)
    assert report["feed_checks"] == 2 and report["fresh_checks"] == 1
    assert report["first_fresh_ns"] == 12 * NS
    assert report["stale_checks"] == {"spot": 0, "up": 1, "down": 1}
    assert report["evaluations"] == 2 and report["blocked"] == {"invalid_pair": 2}
    assert report["first_examples"]["invalid_pair"]["elapsed_ms"] == 12000
    trace.registered_ns = 13 * NS
    assert not trace.summary(sm, True)["complete"]


def test_ab6_end_of_window_still_blocks_after_unmarketable():
    sm = WindowStateMachine("trial", 0, 300 * NS, load_params(AB6))
    sm.set_spot_open(100000)
    for sec in range(230, 266):
        sm.on_spot_tick(100000, sec * NS)
    sm.on_spot_tick(100150, 267 * NS)
    assert not sm.on_book_update(267 * NS, BookTop(0.65, 0.66, 100, 0), DN)
    assert not sm.on_book_update(267 * NS + 301 * MS, BookTop(0.65, 0.66, 100, 0), DN)
    assert sm.blocked_by_reason["ioc_unmarketable"] == 1
    assert not sm.on_book_update(267 * NS + 800 * MS, UP, DN)
    assert not sm.on_book_update(268 * NS + 100 * MS, UP, DN)
    assert sm.blocked_by_reason["build_cutoff_buffer"] == 1
