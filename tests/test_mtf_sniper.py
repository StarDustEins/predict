"""Unit and NautilusTrader BacktestEngine integration tests for the mtf_sniper strategy."""

from __future__ import annotations

from pathlib import Path

import pytest

from poly_mm.backtest import (
    BASE_EPOCH_SEC,
    _run_on_windows,
    build_synthetic_sniper_seed_bars,
    generate_sniper_benchmark_windows,
    run_backtest,
)
from poly_mm.config import StrategyParams, load_params
from poly_mm.ma_regime import ALL_TIMEFRAMES, MultiTimeframeMAEngine, OHLCBar
from poly_mm.pricing import effective_taker_price
from poly_mm.sniper_state_machine import SniperWindowStateMachine
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowPhase,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
NS_PER_SEC = 1_000_000_000
NS_PER_MS = 1_000_000

# 2025-01-01T00:00:00Z -> exact 15m & 1h boundary alignment
W_START = BASE_EPOCH_SEC * NS_PER_SEC
W_END_15M = W_START + 900 * NS_PER_SEC


def _seed_directional_ma(
    params: StrategyParams,
    cutoff_ns: int,
    *,
    end_spot: float = 100_000.0,
    trend_bps_per_hour: float = 45.0,
    seed: int = 7,
) -> MultiTimeframeMAEngine:
    """Create a strictly causal pre-warmed MultiTimeframeMAEngine with clear directional trend."""
    ma = MultiTimeframeMAEngine.from_params(params)
    bars_by_tf = build_synthetic_sniper_seed_bars(
        cutoff_ns=cutoff_ns,
        end_spot=end_spot,
        seed=seed,
        default_sigma_1m_bps=params.default_sigma_1m_bps,
        max_bars=params.ma_max_bars,
        trend_bps_per_hour=trend_bps_per_hour,
    )
    for tf in ALL_TIMEFRAMES:
        ma.seed_klines(tf, bars_by_tf[tf], now_ns=cutoff_ns)
    ma.seed_partial_htf_from_1m(cutoff_ns)
    return ma


def _seed_chop_ma(
    params: StrategyParams,
    cutoff_ns: int,
    *,
    center_spot: float = 100_000.0,
) -> MultiTimeframeMAEngine:
    """Create a strictly causal pre-warmed MA engine in flat/chop regime."""
    ma = MultiTimeframeMAEngine.from_params(params)
    ns_1m = 60 * NS_PER_SEC
    bars_1m: list[OHLCBar] = []
    n_1m = 25 * 60
    for i in range(n_1m):
        open_ns = cutoff_ns - (n_1m - i) * ns_1m
        close_ns = open_ns + ns_1m
        # Symmetric +/- 5 bps alternation -> zero net macro drift
        offset = 0.0005 if (i % 2 == 0) else -0.0005
        o_px = center_spot * (1.0 - offset)
        c_px = center_spot * (1.0 + offset)
        bars_1m.append(
            OHLCBar(
                open_ns=open_ns,
                close_ns=close_ns,
                open=o_px,
                high=max(o_px, c_px) * 1.0003,
                low=min(o_px, c_px) * 0.9997,
                close=c_px,
            )
        )

    def _agg(tf_sec: int) -> list[OHLCBar]:
        tf_ns = tf_sec * NS_PER_SEC
        buckets: dict[int, list[OHLCBar]] = {}
        for b in bars_1m:
            buckets.setdefault((b.open_ns // tf_ns) * tf_ns, []).append(b)
        out: list[OHLCBar] = []
        for b_open in sorted(buckets):
            b_close = b_open + tf_ns
            if b_close > cutoff_ns:
                continue
            grp = buckets[b_open]
            out.append(
                OHLCBar(
                    open_ns=b_open,
                    close_ns=b_close,
                    open=grp[0].open,
                    high=max(x.high for x in grp),
                    low=min(x.low for x in grp),
                    close=grp[-1].close,
                )
            )
        return out[-params.ma_max_bars :]

    ma.seed_klines("1m", bars_1m[-params.ma_max_bars :], now_ns=cutoff_ns)
    ma.seed_klines("5m", _agg(300), now_ns=cutoff_ns)
    ma.seed_klines("15m", _agg(900), now_ns=cutoff_ns)
    ma.seed_klines("1h", _agg(3_600), now_ns=cutoff_ns)
    return ma


def _feed_calm_spot_path(
    sm: SniperWindowStateMachine,
    start_ns: int,
    prices_by_sec: list[tuple[int, float]],
) -> None:
    """Feed calm spot ticks without book updates to set up realistic live 1m/5m bars."""
    for sec, px in prices_by_sec:
        sm.on_spot_tick(px, start_ns + sec * NS_PER_SEC)


# ======================================================================
# 1. Track A: Trend-Aligned Dip Value Snipe (Bullish, Bearish, Chop, Shock)
# ======================================================================


def test_track_a_bullish_dip_maker_and_taker_paths() -> None:
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")
    ma = _seed_directional_ma(params, W_START, end_spot=100_000.0, trend_bps_per_hour=55.0)
    sm = SniperWindowStateMachine("0xDIP_BULL", W_START, W_END_15M, params, ma_engine=ma)

    # Open at 100_000, rally to 100_320 (+32 bps), then calm 1m dip back to 100_080 (-24 bps in 1m)
    _feed_calm_spot_path(
        sm,
        W_START,
        [
            (0, 100_000.0),
            (60, 100_120.0),
            (120, 100_240.0),
            (180, 100_320.0),  # new 1m bar opens at 100_320
            (190, 100_260.0),
            (200, 100_200.0),
            (210, 100_140.0),
            (220, 100_080.0),  # calm -24 bps 1m pullback (> 0.8z), still > spot_open!
        ],
    )
    t_eval = W_START + 225 * NS_PER_SEC
    # Calm spot tick so 500ms/1500ms/3000ms shock is 0 bps
    sm.on_spot_tick(100_080.0, t_eval)

    snap = sm.trend_engine.snapshot(spot=100_080.0, ts_ns=t_eval, sigma_1m_bps=22.0)
    assert snap.macro_ready is True
    assert snap.is_chop is False
    assert snap.macro_score >= params.sniper_macro_trend_min
    assert snap.dip_side == "Up"
    assert snap.dip_z_score >= params.sniper_dip_min_z

    # Moderate underpricing -> Maker Post-Only bid (ask too high for taker EV, bid clears maker EV)
    book_up_maker = BookTop(bid=0.55, ask=0.60)
    book_dn_maker = BookTop(bid=0.39, ask=0.44)
    acts_maker = sm.on_book_update(t_eval, book_up_maker, book_dn_maker)
    assert len(acts_maker) == 1
    assert isinstance(acts_maker[0], PlaceMakerBid)
    assert acts_maker[0].outcome == "Up"
    assert acts_maker[0].intent == OrderIntent.BUILD
    assert acts_maker[0].price < book_up_maker.ask
    assert sm.last_signal_track == "sniper_dip_maker"
    assert sm.pricing_snapshot()["strategy_type"] == "mtf_sniper"

    # Deep panic mispricing -> Taker IOC snipe (clears effective_taker_price + min_taker_ev)
    book_up_taker = BookTop(bid=0.42, ask=0.45)
    book_dn_taker = BookTop(bid=0.54, ask=0.57)
    acts_taker = sm.on_book_update(t_eval + NS_PER_SEC, book_up_taker, book_dn_taker)
    assert len(acts_taker) == 1
    assert isinstance(acts_taker[0], PlaceTakerBuy)
    assert acts_taker[0].outcome == "Up"
    assert acts_taker[0].intent == OrderIntent.BUILD
    assert acts_taker[0].max_price == pytest.approx(0.45)
    assert sm.last_signal_track == "sniper_dip_taker"


def test_track_a_bearish_bounce_mirror_snipes_down() -> None:
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")
    ma = _seed_directional_ma(params, W_START, end_spot=100_000.0, trend_bps_per_hour=-55.0)
    sm = SniperWindowStateMachine("0xDIP_BEAR", W_START, W_END_15M, params, ma_engine=ma)

    # Open at 100_000, drop to 99_680 (-32 bps), then calm 1m bounce to 99_920 (+24 bps in 1m)
    _feed_calm_spot_path(
        sm,
        W_START,
        [
            (0, 100_000.0),
            (60, 99_880.0),
            (120, 99_760.0),
            (180, 99_680.0),
            (190, 99_740.0),
            (200, 99_800.0),
            (210, 99_860.0),
            (220, 99_920.0),
        ],
    )
    t_eval = W_START + 225 * NS_PER_SEC
    sm.on_spot_tick(99_920.0, t_eval)

    snap = sm.trend_engine.snapshot(spot=99_920.0, ts_ns=t_eval, sigma_1m_bps=22.0)
    assert snap.macro_ready is True
    assert snap.macro_score <= -params.sniper_macro_trend_min
    assert snap.dip_side == "Down"
    assert snap.dip_z_score >= params.sniper_dip_min_z

    # Deep panic mispricing on Down -> Taker IOC buys Down
    acts = sm.on_book_update(t_eval, BookTop(bid=0.54, ask=0.57), BookTop(bid=0.42, ask=0.44))
    assert len(acts) == 1
    assert isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].outcome == "Down"
    assert acts[0].intent == OrderIntent.BUILD
    assert sm.last_signal_track == "sniper_dip_taker"


def test_track_a_blocks_in_chop_and_adverse_spot_shock() -> None:
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")

    # 1. Chop regime blocks Track A
    ma_chop = _seed_chop_ma(params, W_START, center_spot=100_000.0)
    sm_chop = SniperWindowStateMachine("0xCHOP", W_START, W_END_15M, params, ma_engine=ma_chop)
    _feed_calm_spot_path(sm_chop, W_START, [(0, 100_000.0), (180, 100_100.0), (200, 99_900.0)])
    t_eval = W_START + 210 * NS_PER_SEC
    sm_chop.on_spot_tick(99_900.0, t_eval)
    acts_chop = sm_chop.on_book_update(
        t_eval,
        BookTop(bid=0.35, ask=0.38),
        BookTop(bid=0.61, ask=0.64),
    )
    assert acts_chop == []
    assert sm_chop.blocked_by_reason.get("dip_chop", 0) >= 1

    # 2. Active adverse SpotShock blocks catching a falling knife in Track A
    ma_bull = _seed_directional_ma(params, W_START, end_spot=100_000.0, trend_bps_per_hour=55.0)
    sm_shock = SniperWindowStateMachine("0xSHOCK", W_START, W_END_15M, params, ma_engine=ma_bull)
    _feed_calm_spot_path(
        sm_shock,
        W_START,
        [(0, 100_000.0), (60, 100_150.0), (120, 100_250.0), (180, 100_320.0)],
    )
    t_shock = W_START + 200 * NS_PER_SEC
    sm_shock.on_spot_tick(100_320.0, t_shock)
    # Violent -20 bps drop in 400ms -> triggers SpotShock 500ms guard!
    sm_shock.on_spot_tick(100_120.0, t_shock + 400 * NS_PER_MS)
    acts_shock = sm_shock.on_book_update(
        t_shock + 450 * NS_PER_MS,
        BookTop(bid=0.40, ask=0.43),
        BookTop(bid=0.56, ask=0.59),
    )
    assert acts_shock == []
    assert sm_shock.blocked_by_reason.get("dip_spot_shock", 0) >= 1


# ======================================================================
# 2. Track B: Settlement Countdown & 60s TWAP Lock-In Snipe
# ======================================================================


def test_track_b_settle_twap_lockin_taker_maker_fee_and_adverse_mom_guards() -> None:
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")
    ma = _seed_directional_ma(params, W_START, end_spot=100_000.0, trend_bps_per_hour=35.0)
    sm = SniperWindowStateMachine("0xSETTLE", W_START, W_END_15M, params, ma_engine=ma)

    # Strong rally above open and steady into final 60s TWAP lock-in (tau = 20s -> 67% TWAP locked!)
    ticks = [(0, 100_000.0)] + [(s, 100_420.0) for s in range(60, 885, 10)]
    _feed_calm_spot_path(sm, W_START, ticks)

    t_tau20 = W_END_15M - 20 * NS_PER_SEC
    sm.on_spot_tick(100_420.0, t_tau20)

    # Fair prob is near 0.99; ask at 0.86 lags badly -> clears Theta=0.05 taker fee easily!
    p_eff_86 = effective_taker_price(0.86, params.taker_fee_theta)
    assert p_eff_86 > 0.86  # dynamic Polymarket fee applied
    acts_taker = sm.on_book_update(
        t_tau20,
        BookTop(bid=0.84, ask=0.86),
        BookTop(bid=0.13, ask=0.15),
    )
    assert len(acts_taker) == 1
    assert isinstance(acts_taker[0], PlaceTakerBuy)
    assert acts_taker[0].outcome == "Up"
    assert acts_taker[0].intent == OrderIntent.BUILD
    assert acts_taker[0].max_price == pytest.approx(0.86)
    assert sm.last_signal_track == "sniper_settle_taker"

    # Insufficient EV after exact Polymarket fee (p_model ~0.86, ask=0.85 -> fee leaves <3.5c EV)
    sm_fee = SniperWindowStateMachine(
        "0xSETTLE_FEE",
        W_START,
        W_END_15M,
        params.model_copy(update={"sniper_allow_maker": False}),
        ma_engine=_seed_directional_ma(
            params, W_START, end_spot=100_000.0, trend_bps_per_hour=0.0
        ),
    )
    _feed_calm_spot_path(
        sm_fee,
        W_START,
        [(0, 100_000.0)] + [(s, 100_100.0) for s in range(60, 780, 30)],
    )
    t_tau120 = W_END_15M - 120 * NS_PER_SEC
    sm_fee.on_spot_tick(100_100.0, t_tau120)
    p_up = sm_fee.last_p_model_up
    assert p_up is not None and params.sniper_settle_min_fair_prob <= p_up <= 0.94
    tight_ask = round(p_up - 0.01, 2)
    acts_tight = sm_fee.on_book_update(
        t_tau120,
        BookTop(bid=tight_ask - 0.02, ask=tight_ask),
        BookTop(bid=0.05, ask=0.08),
    )
    assert acts_tight == []
    assert sm_fee.blocked_by_reason.get("settle_insufficient_ev", 0) >= 1

    # Violent 1m reversal against Up (> sniper_settle_max_adverse_1m_bps=10 bps) -> blocked!
    sm_rev = SniperWindowStateMachine(
        "0xSETTLE_REV",
        W_START,
        W_END_15M,
        params,
        ma_engine=_seed_directional_ma(
            params, W_START, end_spot=100_000.0, trend_bps_per_hour=30.0
        ),
    )
    _feed_calm_spot_path(
        sm_rev,
        W_START,
        [(0, 100_000.0)]
        + [(s, 100_550.0) for s in range(60, 845, 10)]
        + [(850, 100_500.0), (860, 100_440.0), (870, 100_380.0)],
    )
    t_rev = W_START + 875 * NS_PER_SEC
    sm_rev.on_spot_tick(100_380.0, t_rev)
    acts_rev = sm_rev.on_book_update(
        t_rev,
        BookTop(bid=0.80, ask=0.82),
        BookTop(bid=0.17, ask=0.19),
    )
    assert acts_rev == []
    assert sm_rev.blocked_by_reason.get("settle_adverse_1m_mom", 0) >= 1

    # Maker Post-Only path at tau=45s (>= sniper_settle_maker_min_tau_sec=22s)
    sm_mk = SniperWindowStateMachine(
        "0xSETTLE_MK",
        W_START,
        W_END_15M,
        params.model_copy(update={"sniper_allow_taker": False}),
        ma_engine=_seed_directional_ma(
            params, W_START, end_spot=100_000.0, trend_bps_per_hour=35.0
        ),
    )
    _feed_calm_spot_path(
        sm_mk,
        W_START,
        [(0, 100_000.0)] + [(s, 100_420.0) for s in range(60, 855, 10)],
    )
    t_tau45 = W_END_15M - 45 * NS_PER_SEC
    sm_mk.on_spot_tick(100_420.0, t_tau45)
    acts_mk = sm_mk.on_book_update(
        t_tau45,
        BookTop(bid=0.88, ask=0.92),
        BookTop(bid=0.07, ask=0.11),
    )
    assert len(acts_mk) == 1
    assert isinstance(acts_mk[0], PlaceMakerBid)
    assert acts_mk[0].outcome == "Up"
    assert acts_mk[0].intent == OrderIntent.BUILD
    assert acts_mk[0].price == pytest.approx(0.88)
    assert sm_mk.last_signal_track == "sniper_settle_maker"


# ======================================================================
# 3. Kelly Clip Sizing, Max Entries, Cooldown & No-Opposite BUILD
# ======================================================================


def test_kelly_clip_sizing_max_entries_and_inventory_caps() -> None:
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")
    sm = SniperWindowStateMachine("0xKELLY", W_START, W_END_15M, params)

    # Low EV -> scaled down toward sniper_min_clip_scale (0.5 * 10 = 5.0)
    sz_low = sm._compute_sniper_size(p_model=0.60, p_eff=0.56)  # f_kelly = 0.04 / 0.44 = 0.0909
    # High EV -> full clip_shares (10.0)
    sz_high = sm._compute_sniper_size(p_model=0.95, p_eff=0.80)  # f_kelly = 0.15 / 0.20 = 0.75
    assert sz_low == pytest.approx(5.05, abs=0.1)
    assert sz_high == pytest.approx(10.0)
    assert sz_low < sz_high

    # Respects remaining max_net_shares capacity
    sm.on_fill(
        "Up",
        14.0,
        0.60,
        is_taker=True,
        ts_ns=W_START + 100 * NS_PER_SEC,
        intent=OrderIntent.BUILD,
    )
    sz_rem = sm._compute_sniper_size(p_model=0.95, p_eff=0.80)
    assert sz_rem == pytest.approx(6.0)  # 20.0 - 14.0 = 6.0

    # Entry cooldown blocks immediate second entry
    t_cool = W_START + 105 * NS_PER_SEC
    sm.set_spot_open(100_000.0)
    sm.last_spot = 100_400.0
    acts_cd = sm.on_book_update(t_cool, BookTop(bid=0.80, ask=0.82), BookTop(bid=0.17, ask=0.19))
    assert acts_cd == []
    assert sm.blocked_by_reason.get("entry_cooldown", 0) == 1

    # Max entries reached (2/2) blocks further entries even if capacity remains
    sm.on_fill(
        "Up",
        2.0,
        0.60,
        is_taker=True,
        ts_ns=W_START + 130 * NS_PER_SEC,
        intent=OrderIntent.BUILD,
    )
    assert sm.entries_filled == 2
    acts_max = sm.on_book_update(
        W_START + 200 * NS_PER_SEC,
        BookTop(bid=0.80, ask=0.82),
        BookTop(bid=0.17, ask=0.19),
    )
    assert acts_max == []
    assert sm.blocked_by_reason.get("max_entries_reached", 0) == 1


# ======================================================================
# 4. Resting Maker Order Protection (SpotShock, EV Decay, Settlement Cutoff)
# ======================================================================


def test_resting_order_auto_cancels_on_spot_shock_ev_decay_and_cutoff() -> None:
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")
    ma = _seed_directional_ma(params, W_START, end_spot=100_000.0, trend_bps_per_hour=35.0)

    # 1. SpotShock cancel -> reason="spot_shock_com" + cooldown
    sm1 = SniperWindowStateMachine("0xCOM", W_START, W_END_15M, params, ma_engine=ma)
    sm1.on_spot_tick(100_000.0, W_START)
    t1 = W_START + 200 * NS_PER_SEC
    sm1.on_spot_tick(100_150.0, t1)
    sm1.on_order_acked("ORD-1", "Up", 0.52, 8.0, OrderIntent.BUILD, t1)
    acts_com = sm1.on_spot_tick(100_040.0, t1 + 400 * NS_PER_MS)  # -11 bps in 400ms
    assert len(acts_com) == 1
    assert isinstance(acts_com[0], CancelOrder)
    assert acts_com[0].client_order_id == "ORD-1"
    assert acts_com[0].reason == "spot_shock_com"
    assert sm1.phase == WindowPhase.COOLDOWN
    assert sm1.cancel_cooldown_until_ns > t1 + 400 * NS_PER_MS

    # 2. EV decay cancel -> reason="ev_decay" (p_model drops below price + cancel_min_edge)
    sm2 = SniperWindowStateMachine(
        "0xEV",
        W_START,
        W_END_15M,
        params.model_copy(update={"cancel_on_move_enabled": False}),
        ma_engine=_seed_directional_ma(
            params, W_START, end_spot=100_000.0, trend_bps_per_hour=0.0
        ),
    )
    sm2.on_spot_tick(100_000.0, W_START)
    t2 = W_START + 300 * NS_PER_SEC
    sm2.on_spot_tick(100_050.0, t2)
    # Resting bid at 0.56 while p_model_up drops well below 0.565 when spot moves below open
    sm2.on_order_acked("ORD-2", "Up", 0.56, 8.0, OrderIntent.BUILD, t2)
    acts_ev = sm2.on_spot_tick(99_900.0, t2 + 10 * NS_PER_SEC)
    assert len(acts_ev) == 1
    assert isinstance(acts_ev[0], CancelOrder)
    assert acts_ev[0].reason == "ev_decay"

    # 3. Settlement cutoff cancel -> reason="settlement_cutoff" (tau < 22s)
    sm3 = SniperWindowStateMachine(
        "0xCUTOFF",
        W_START,
        W_END_15M,
        params,
        ma_engine=_seed_directional_ma(
            params, W_START, end_spot=100_000.0, trend_bps_per_hour=35.0
        ),
    )
    sm3.on_spot_tick(100_000.0, W_START)
    t3 = W_END_15M - 30 * NS_PER_SEC
    sm3.on_spot_tick(100_400.0, t3)
    sm3.on_order_acked("ORD-3", "Up", 0.85, 8.0, OrderIntent.BUILD, t3)
    acts_cut = sm3.on_spot_tick(100_400.0, W_END_15M - 18 * NS_PER_SEC)  # tau = 18s < 22s
    assert len(acts_cut) == 1
    assert isinstance(acts_cut[0], CancelOrder)
    assert acts_cut[0].reason == "settlement_cutoff"


# ======================================================================
# 5. Extreme-Tail TP_LOCK (<= 0.02) + RequestMerge
# ======================================================================


def test_extreme_tail_tp_lock_taker_maker_and_merge() -> None:
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")
    sm = SniperWindowStateMachine("0xTP", W_START, W_END_15M, params)
    sm.on_spot_tick(100_000.0, W_START)
    t0 = W_START + 200 * NS_PER_SEC
    sm.on_spot_tick(100_600.0, t0)

    # 1. Small position (10 sh * 0.02 = $0.20 < $1.02 notional) -> zero-fee Maker dust TP_LOCK
    sm.on_fill(
        "Up",
        10.0,
        0.60,
        is_taker=False,
        ts_ns=t0,
        client_order_id="B1",
        intent=OrderIntent.BUILD,
    )
    acts_mk = sm.on_book_update(
        t0 + 20 * NS_PER_SEC,
        BookTop(bid=0.97, ask=0.99),
        BookTop(bid=0.01, ask=0.02),
    )
    assert len(acts_mk) == 1
    assert isinstance(acts_mk[0], PlaceMakerBid)
    assert acts_mk[0].outcome == "Down"
    assert acts_mk[0].price == pytest.approx(0.01)
    assert acts_mk[0].intent == OrderIntent.TP_LOCK

    # Fill maker TP_LOCK -> triggers RequestMerge
    sm.on_order_acked("TP1", "Down", 0.01, 10.0, OrderIntent.TP_LOCK, t0 + 20 * NS_PER_SEC)
    sm.on_fill(
        "Down",
        10.0,
        0.01,
        is_taker=False,
        ts_ns=t0 + 25 * NS_PER_SEC,
        client_order_id="TP1",
        intent=OrderIntent.TP_LOCK,
    )
    assert sm.tp_cycles == 1
    assert sm.sl_exits == 0
    merge_act = sm.check_merge(t0 + 25 * NS_PER_SEC)
    assert isinstance(merge_act, RequestMerge)
    assert merge_act.matched_shares == pytest.approx(10.0)
    sm.on_merge_confirmed(10.0)
    assert sm.merged_shares == pytest.approx(10.0)
    assert sm.abs_net == pytest.approx(0.0)

    # 2. Large position (60 sh * 0.02 = $1.20 >= $1.02) -> notional-gated IOC Taker TP_LOCK
    sm2 = SniperWindowStateMachine(
        "0xTP_TAKER",
        W_START,
        W_END_15M,
        params.model_copy(update={"max_net_shares": 100.0}),
    )
    sm2.on_spot_tick(100_000.0, W_START)
    sm2.on_spot_tick(100_600.0, t0)
    sm2.on_fill(
        "Up",
        60.0,
        0.60,
        is_taker=True,
        ts_ns=t0,
        client_order_id="B2",
        intent=OrderIntent.BUILD,
    )
    acts_tk = sm2.on_book_update(
        t0 + 20 * NS_PER_SEC,
        BookTop(bid=0.97, ask=0.99),
        BookTop(bid=0.01, ask=0.02),
    )
    assert len(acts_tk) == 1
    assert isinstance(acts_tk[0], PlaceTakerBuy)
    assert acts_tk[0].outcome == "Down"
    assert acts_tk[0].intent == OrderIntent.TP_LOCK
    assert acts_tk[0].shares == pytest.approx(60.0)
    assert acts_tk[0].max_price == pytest.approx(0.02)


# ======================================================================
# 6. Taker BUILD Accounting Invariant (NEVER Increments sl_exits / _in_stop_loss)
# ======================================================================


def test_taker_build_inflight_guard_and_zero_sl_pollution() -> None:
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")
    ma = _seed_directional_ma(params, W_START, end_spot=100_000.0, trend_bps_per_hour=35.0)
    sm = SniperWindowStateMachine("0xTK_ACCT", W_START, W_END_15M, params, ma_engine=ma)

    ticks = [(0, 100_000.0)] + [(s, 100_420.0) for s in range(60, 885, 10)]
    _feed_calm_spot_path(sm, W_START, ticks)
    t0 = W_END_15M - 20 * NS_PER_SEC
    sm.on_spot_tick(100_420.0, t0)

    # First book update emits PlaceTakerBuy(BUILD)
    acts1 = sm.on_book_update(t0, BookTop(bid=0.84, ask=0.86), BookTop(bid=0.13, ask=0.15))
    assert len(acts1) == 1 and isinstance(acts1[0], PlaceTakerBuy)
    assert acts1[0].intent == OrderIntent.BUILD

    # Submit taker BUILD -> in-flight guard blocks duplicate concurrent IOC bursts
    sm.on_taker_submitted("TK-BUILD-1", t0, shares=acts1[0].shares, intent=OrderIntent.BUILD)
    assert sm._in_stop_loss is False
    assert sm.sl_exits == 0

    acts_dup = sm.on_book_update(
        t0 + 100 * NS_PER_MS,
        BookTop(bid=0.84, ask=0.86),
        BookTop(bid=0.13, ask=0.15),
    )
    assert acts_dup == []
    assert sm.blocked_by_reason.get("taker_inflight", 0) == 1

    # Cancel / expire taker BUILD -> still zero sl_exits, _in_stop_loss False
    sm.on_order_canceled("TK-BUILD-1")
    assert sm.sl_exits == 0
    assert sm._in_stop_loss is False

    # Re-submit and fill taker BUILD (partial + final) -> counts as 1 entry, zero sl_exits
    acts2 = sm.on_book_update(
        t0 + 200 * NS_PER_MS,
        BookTop(bid=0.84, ask=0.86),
        BookTop(bid=0.13, ask=0.15),
    )
    assert len(acts2) == 1 and isinstance(acts2[0], PlaceTakerBuy)
    sm.on_taker_submitted("TK-BUILD-2", t0 + 200 * NS_PER_MS, shares=10.0, intent=OrderIntent.BUILD)
    sm.on_fill(
        "Up",
        4.0,
        0.86,
        is_taker=True,
        ts_ns=t0 + 250 * NS_PER_MS,
        fee=0.02,
        client_order_id="TK-BUILD-2",
        intent=OrderIntent.BUILD,
        order_closed=False,
    )
    sm.on_fill(
        "Up",
        6.0,
        0.86,
        is_taker=True,
        ts_ns=t0 + 300 * NS_PER_MS,
        fee=0.03,
        client_order_id="TK-BUILD-2",
        intent=OrderIntent.BUILD,
        order_closed=True,
    )
    assert sm.entries_filled == 1
    assert sm.entries_by_track.get("sniper_settle_taker", 0) == 1
    assert sm.taker_fills == 2
    assert sm.up_shares == pytest.approx(10.0)
    assert sm.sl_exits == 0
    assert sm.flips == 0
    assert sm._in_stop_loss is False


def test_no_opposite_build_and_opt_in_stop_loss_and_buy_only_invariant() -> None:
    params_default = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")
    sm = SniperWindowStateMachine("0xNO_OPP", W_START, W_END_15M, params_default)
    sm.on_spot_tick(100_000.0, W_START)
    # Hold Up inventory, then spot drops hard so Down is the Track B candidate
    sm.on_fill(
        "Up",
        10.0,
        0.55,
        is_taker=True,
        ts_ns=W_START + 100 * NS_PER_SEC,
        client_order_id="B1",
        intent=OrderIntent.BUILD,
    )
    _feed_calm_spot_path(sm, W_START, [(s, 99_500.0) for s in range(200, 885, 30)])
    t_late = W_END_15M - 20 * NS_PER_SEC
    sm.on_spot_tick(99_500.0, t_late)

    # Default sniper_enable_stop_loss=False: never buys Down as BUILD against our own Up position
    acts_no_sl = sm.on_book_update(
        t_late,
        BookTop(bid=0.13, ask=0.15),
        BookTop(bid=0.82, ask=0.84),
    )
    assert acts_no_sl == []
    assert sm.blocked_by_reason.get("sniper_no_opposite_build", 0) >= 1
    assert sm.sl_exits == 0

    # Opt-in sniper_enable_stop_loss=True: triggers HARD_SL buy-opposite and increments sl_exits
    params_sl = params_default.model_copy(update={"sniper_enable_stop_loss": True})
    sm_sl = SniperWindowStateMachine("0xOPT_SL", W_START, W_END_15M, params_sl)
    sm_sl.on_spot_tick(100_000.0, W_START)
    sm_sl.on_fill(
        "Up",
        10.0,
        0.65,
        is_taker=True,
        ts_ns=W_START + 100 * NS_PER_SEC,
        client_order_id="B1",
        intent=OrderIntent.BUILD,
    )
    _feed_calm_spot_path(sm_sl, W_START, [(s, 99_500.0) for s in range(200, 885, 30)])
    sm_sl.on_spot_tick(99_500.0, t_late)
    acts_sl = sm_sl.on_book_update(
        t_late,
        BookTop(bid=0.18, ask=0.20),
        BookTop(bid=0.78, ask=0.80),
    )
    assert len(acts_sl) == 1
    assert isinstance(acts_sl[0], PlaceTakerBuy)
    assert acts_sl[0].outcome == "Down"
    assert acts_sl[0].intent == OrderIntent.HARD_SL
    sm_sl.on_taker_submitted("SL-1", t_late, shares=10.0, intent=OrderIntent.HARD_SL)
    sm_sl.on_fill(
        "Down",
        10.0,
        0.80,
        is_taker=True,
        ts_ns=t_late + 100 * NS_PER_MS,
        client_order_id="SL-1",
        intent=OrderIntent.HARD_SL,
    )
    assert sm_sl.sl_exits == 1
    # Buy-Only invariant: every emitted action is strictly one of the 4 buy-only action types
    for act in acts_sl:
        assert isinstance(act, (PlaceMakerBid, PlaceTakerBuy, CancelOrder, RequestMerge))


# ======================================================================
# 7. NautilusTrader BacktestEngine End-to-End Integration Tests
# ======================================================================


@pytest.mark.parametrize(
    ("config_name", "n_windows"),
    [
        ("btc_15m_mtf_sniper_paper.json", 4),
        ("btc_15m_mtf_sniper_compounding.json", 4),
        ("btc_1h_mtf_sniper_paper.json", 3),
    ],
)
def test_nautilus_backtest_mtf_sniper_configs_e2e(config_name: str, n_windows: int) -> None:
    params = load_params(CONFIG_DIR / config_name)
    s1 = run_backtest(params, n_windows=n_windows, seed=42, name=config_name)
    s2 = run_backtest(params, n_windows=n_windows, seed=42, name=config_name)

    # Strict Buy-Only invariant + full determinism
    assert s1.n_windows == n_windows
    assert s1.sell_orders_submitted == 0
    assert s1.total_pnl == pytest.approx(s2.total_pnl, abs=1e-9)
    assert s1.orders_submitted == s2.orders_submitted
    assert s1.maker_fills == s2.maker_fills
    assert s1.taker_fills == s2.taker_fills
    if params.dynamic_sizing_enabled:
        assert s1.initial_bankroll_usdc == pytest.approx(params.paper_initial_bankroll_usdc)
        assert s1.final_equity_usdc is not None


def test_nautilus_backtest_sniper_benchmark_btc_15m_positive_pnl() -> None:
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")
    windows = generate_sniper_benchmark_windows(n_windows=8, seed=42, interval_mins=15)
    seed_bars = build_synthetic_sniper_seed_bars(
        cutoff_ns=windows[0].start_ns,
        end_spot=windows[0].spot_open,
        seed=42,
        default_sigma_1m_bps=params.default_sigma_1m_bps,
        max_bars=params.ma_max_bars,
        trend_bps_per_hour=28.0,
    )
    summary = _run_on_windows(
        windows,
        params,
        name="btc_15m_sniper_benchmark",
        cancel_latency_ms=50,
        base_latency_ms=20,
        ma_seed_bars=seed_bars,
    )

    assert summary.n_windows == 8
    assert summary.sell_orders_submitted == 0
    assert (summary.maker_fills + summary.taker_fills) > 0
    assert summary.total_pnl > 0.0, (
        f"Expected positive PnL on sniper benchmark, got {summary.total_pnl:.2f} "
        f"(fills={summary.maker_fills}+{summary.taker_fills}, blocked={summary.blocked_by_reason})"
    )
    assert summary.regime_breakdown["sniper_trend_dip"].net_pnl > 0.0
    assert summary.regime_breakdown["sniper_settle_lag"].net_pnl > 0.0
    assert summary.blocked_by_reason.get("dip_spot_shock", 0) > 0
