"""Unit tests for PreOpen-V2 (multi-asset, horizon-matched 5m/15m, Spot+Perp+Peer)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from poly_mm import state_machine as _sm
from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
from poly_mm.intel import MarketIntelConfig, MarketIntelHub
from poly_mm.preopen_mr_5m import (
    PreOpenMr5mParams,
    PreOpenMr5mStateMachine,
    compute_preopen_v2_score,
)
from poly_mm.service import build_multi_strategy_runtime, load_service_manifest

_MIN_MS = 60_000
_NS_PER_MS = 1_000_000


def _make_spot_bars(
    n: int,
    *,
    start_ms: int = 1_760_000_000_000,
    start_px: float = 100_000.0,
    drift_per_bar: float = -25.0,
    tbuy_ratio: float = 0.25,
) -> list[Closed1mBar]:
    bars: list[Closed1mBar] = []
    px = start_px
    for i in range(n):
        nxt = max(10.0, px + drift_per_bar)
        hi = max(px, nxt) + 5.0
        lo = min(px, nxt) - 5.0
        vol = 100.0
        bars.append(
            Closed1mBar(
                open_ms=start_ms + i * _MIN_MS,
                open=px,
                high=hi,
                low=lo,
                close=nxt,
                volume=vol,
                taker_buy_base=vol * tbuy_ratio,
                quote_volume=vol * nxt,
            )
        )
        px = nxt
    return bars


def _make_perp_bars(
    spot_bars: list[Closed1mBar],
    *,
    basis_bps_start: float = 0.0,
    basis_bps_end: float = 0.0,
    tbuy_ratio: float = 0.25,
) -> list[tuple[int, float, float, float]]:
    n = len(spot_bars)
    out: list[tuple[int, float, float, float]] = []
    for i, b in enumerate(spot_bars):
        frac = i / max(n - 1, 1)
        bps = basis_bps_start + frac * (basis_bps_end - basis_bps_start)
        p_close = b.close * (1.0 + bps / 1e4)
        out.append((b.open_ms, p_close, 200.0, 200.0 * tbuy_ratio))
    return out


def test_v2_5m_and_15m_full_and_spot_fallback() -> None:
    btc_spot = _make_spot_bars(260, start_px=100_000.0, drift_per_bar=-35.0, tbuy_ratio=0.20)
    eth_spot = _make_spot_bars(260, start_px=3_000.0, drift_per_bar=-1.2, tbuy_ratio=0.20)
    sol_spot = _make_spot_bars(260, start_px=150.0, drift_per_bar=-0.06, tbuy_ratio=0.20)

    btc_perp = _make_perp_bars(btc_spot, basis_bps_start=-2.0, basis_bps_end=+4.0, tbuy_ratio=0.15)
    eth_perp = _make_perp_bars(eth_spot, basis_bps_start=-1.0, basis_bps_end=+2.0, tbuy_ratio=0.15)
    sol_perp = _make_perp_bars(sol_spot, basis_bps_start=-1.0, basis_bps_end=+2.0, tbuy_ratio=0.15)

    res_5m_full = compute_preopen_v2_score(
        btc_spot,
        symbol="BTC",
        signal_version="v2_5m",
        perp_bars=btc_perp,
        peer_spot_bars={"ETH": eth_spot, "SOL": sol_spot},
        peer_perp_bars={"ETH": eth_perp, "SOL": sol_perp},
    )
    assert res_5m_full is not None
    assert res_5m_full.mode == "full"
    assert res_5m_full.score > res_5m_full.hi_cutoff  # Strong oversold -> predicts Up
    assert res_5m_full.p_ofi_15m is not None and res_5m_full.p_ofi_15m < 0.0
    assert res_5m_full.basis_chg_5m is not None

    # Basis convergence carries positive sign: rising basis boosts Up score
    btc_perp_flat = _make_perp_bars(
        btc_spot, basis_bps_start=0.0, basis_bps_end=0.0, tbuy_ratio=0.15
    )
    btc_perp_surge = _make_perp_bars(
        btc_spot, basis_bps_start=0.0, basis_bps_end=0.0, tbuy_ratio=0.15
    )
    last_ms, last_c, last_v, last_tb = btc_perp_surge[-1]
    btc_perp_surge[-1] = (last_ms, last_c * 1.0008, last_v, last_tb)  # +8 bps basis jump
    res_flat = compute_preopen_v2_score(
        btc_spot,
        symbol="BTC",
        signal_version="v2_5m",
        perp_bars=btc_perp_flat,
        peer_perp_bars={"ETH": eth_perp, "SOL": sol_perp},
    )
    res_surge = compute_preopen_v2_score(
        btc_spot,
        symbol="BTC",
        signal_version="v2_5m",
        perp_bars=btc_perp_surge,
        peer_perp_bars={"ETH": eth_perp, "SOL": sol_perp},
    )
    assert res_flat is not None and res_surge is not None
    assert res_surge.score > res_flat.score

    # Graceful fail-open fallback to Spot-Only when Perp/Peer missing
    res_spot_only = compute_preopen_v2_score(
        btc_spot,
        symbol="BTC",
        signal_version="v2_5m",
        perp_bars=None,
        peer_perp_bars=None,
    )
    assert res_spot_only is not None
    assert res_spot_only.mode == "spot"
    assert res_spot_only.hi_cutoff == pytest.approx(0.9562)

    # 15m horizon uses full mode when peer spot + perp are present
    res_15m = compute_preopen_v2_score(
        eth_spot,
        symbol="ETH",
        signal_version="v2_15m",
        perp_bars=eth_perp,
        peer_spot_bars={"BTC": btc_spot, "SOL": sol_spot},
        peer_perp_bars={"BTC": btc_perp, "SOL": sol_perp},
    )
    assert res_15m is not None
    assert res_15m.mode == "full"
    assert res_15m.score > res_15m.hi_cutoff


def test_intel_hub_strict_causality_and_symbol_isolation() -> None:
    hub = MarketIntelHub(
        MarketIntelConfig(enabled=True, symbol="BTC", extra_symbols=["ETH", "SOL"])
    )
    btc_trk = HarMr1hTracker()
    eth_trk = HarMr1hTracker()
    hub.register_har_tracker(btc_trk, symbol="BTC")
    hub.register_har_tracker(eth_trk, symbol="ETH")

    btc_bars = _make_spot_bars(
        10, start_ms=1_760_000_000_000, start_px=95_000.0, drift_per_bar=10.0
    )
    eth_bars = _make_spot_bars(10, start_ms=1_760_000_000_000, start_px=3_200.0, drift_per_bar=1.0)
    hub.seed_spot_bars("BTC", btc_bars)
    hub.seed_spot_bars("ETH", eth_bars)
    hub.seed_perp_bars("BTC", _make_perp_bars(btc_bars))
    hub.seed_perp_bars("ETH", _make_perp_bars(eth_bars))

    # Strict causality: ts_ns halfway through bar 5 only sees bars 0..4 (close_ns <= ts_ns)
    cutoff_ns = (btc_bars[4].open_ms + _MIN_MS) * _NS_PER_MS
    assert len(hub.causal_spot_bars("BTC", cutoff_ns)) == 5
    assert len(hub.causal_perp_bars("BTC", cutoff_ns)) == 5
    assert hub.causal_spot_bars("ETH", cutoff_ns)[-1].close < 5_000.0
    assert hub.causal_spot_bars("BTC", cutoff_ns)[-1].close > 90_000.0


def test_state_machine_v2_fires_inside_window_and_emits_probes() -> None:
    start_ms = 1_760_000_000_000
    btc_bars = _make_spot_bars(
        260, start_ms=start_ms, start_px=100_000.0, drift_per_bar=-35.0, tbuy_ratio=0.15
    )
    eth_bars = _make_spot_bars(
        260, start_ms=start_ms, start_px=3_000.0, drift_per_bar=-1.5, tbuy_ratio=0.15
    )
    sol_bars = _make_spot_bars(
        260, start_ms=start_ms, start_px=150.0, drift_per_bar=-0.08, tbuy_ratio=0.15
    )

    trk = HarMr1hTracker()
    trk.seed_closed_1m_bars(btc_bars)
    hub = MarketIntelHub(
        MarketIntelConfig(enabled=True, symbol="BTC", extra_symbols=["ETH", "SOL"])
    )
    hub.seed_spot_bars("BTC", btc_bars)
    hub.seed_spot_bars("ETH", eth_bars)
    hub.seed_spot_bars("SOL", sol_bars)
    hub.seed_perp_bars("BTC", _make_perp_bars(btc_bars, tbuy_ratio=0.15))
    hub.seed_perp_bars("ETH", _make_perp_bars(eth_bars, tbuy_ratio=0.15))
    hub.seed_perp_bars("SOL", _make_perp_bars(sol_bars, tbuy_ratio=0.15))

    # Next 5m window starts 120s after last closed bar's close_ms
    last_close_ns = btc_bars[-1].close_ns
    win_start_ns = last_close_ns + 120_000_000_000
    win_end_ns = win_start_ns + 300_000_000_000

    params = PreOpenMr5mParams(
        symbol="BTC",
        interval_mins=5,
        signal_version="v2_5m",
        order_size=5.0,
        max_net_shares=5.0,
        twap_semi_lock_probe_enabled=False,
    )
    sm = PreOpenMr5mStateMachine(
        "0xv2_test",
        win_start_ns,
        win_end_ns,
        params,
        tracker=trk,
        intel_hub=hub,
    )
    book_up = _sm.BookTop(bid=0.49, ask=0.50, bid_size=500.0, ask_size=500.0)
    book_dn = _sm.BookTop(bid=0.50, ask=0.51, bid_size=500.0, ask_size=500.0)

    # At -85s: emits probe_90s, does not enter yet
    acts_early = sm.on_book_update(win_start_ns - 85_000_000_000, book_up, book_dn)
    assert acts_early == []
    probes_90 = sm.drain_probes()
    assert len(probes_90) == 1
    assert probes_90[0]["signal_version"] == "v2_5m"
    assert probes_90[0]["signal_mode"] == "full"

    # At -68s: enters Buy Up Capped-FAK
    acts_entry = sm.on_book_update(win_start_ns - 68_000_000_000, book_up, book_dn)
    assert len(acts_entry) == 1
    assert isinstance(acts_entry[0], _sm.PlaceTakerBuy)
    assert acts_entry[0].outcome == "Up"
    assert acts_entry[0].max_price == pytest.approx(0.50)


def test_core4_paper_manifest_dry_run_builds_cleanly() -> None:
    manifest_path = Path("config/research/paper_service_preopen_v2_core4.json")
    manifest = load_service_manifest(manifest_path)
    runtime = build_multi_strategy_runtime(
        manifest,
        dry_run=True,
        tg_enabled=False,
    )
    try:
        assert len(runtime.slots) == 4
        ids = [s.strategy_id.value for s in runtime.slots]
        assert ids == [
            "PREOPEN-V2-BTC5M",
            "PREOPEN-V2-ETH5M",
            "PREOPEN-V2-BTC15M",
            "PREOPEN-V2-ETH15M",
        ]
        assert runtime.intel_hub is not None
        assert set(runtime.intel_hub.tracked_symbols) >= {"BTC", "ETH", "SOL"}
    finally:
        runtime.close()


def test_preopen_v3_ma_gravity_maker_first_cancel_and_taker_fallback() -> None:
    """PreOpen-MA-V3 posts 0%-fee Maker bid at 0.50, cancels at -63s, and falls back to Taker."""
    from poly_mm.preopen_mr_5m import compute_preopen_v3_ma_score

    # 300 calm 1m bars at 3000.0 followed by a sharp 5m selloff + 1m climax down to 2970.0
    base_ms = 1_796_700_000_000 - (1_796_700_000_000 % 300_000)
    bars: list[Closed1mBar] = []
    for i in range(300):
        px = 3000.0 + (0.5 if i % 2 == 0 else -0.5)
        if i >= 295:
            px = 3000.0 - 6.0 * (i - 294)  # sharp drop down to 2970 on bar 299
        bars.append(
            Closed1mBar(
                open_ms=base_ms + i * 60_000,
                open=px + 1.0,
                high=px + 2.0,
                low=px - 2.0,
                close=px,
                volume=100.0,
                quote_volume=100.0 * px,
                taker_buy_base=40.0,
            )
        )
    res = compute_preopen_v3_ma_score(bars, lo_cutoff=-1.15, hi_cutoff=1.15)
    assert res is not None
    assert res.mode == "v3_ma"
    assert res.score >= 1.30  # strong upward MA magnet pull!
    assert res.ret_1m_atr is not None and res.ret_1m_atr < -0.15

    tracker = HarMr1hTracker()
    win_start_ms = base_ms + 301 * 60_000
    win_start_ns = win_start_ms * 1_000_000
    tracker.seed_closed_1m_bars(bars, now_ns=win_start_ns - 85_000_000_000)

    params = PreOpenMr5mParams(
        symbol="ETH",
        interval_mins=5,
        signal_version="v3_ma_5m",
        use_perp_and_peers=False,
        use_frozen_cutoffs=False,
        climax_1m_gate=True,
        climax_1m_atr_min=0.15,
        maker_first_enabled=True,
        maker_start_t_rel=-88.0,
        maker_cancel_t_rel=-63.0,
        maker_max_bid=0.50,
        taker_fallback_enabled=True,
        taker_fallback_min_score=1.30,
        taker_fallback_max_ask=0.51,
        hi_cutoff=1.15,
        lo_cutoff=-1.15,
        max_ask=0.53,
        max_book_spread=0.04,
        min_bars_required=260,
    )
    sm = PreOpenMr5mStateMachine(
        condition_id="0xv3_eth",
        window_start_ns=win_start_ns,
        window_end_ns=win_start_ns + 300_000_000_000,
        params=params,
        tracker=tracker,
    )
    # Typical ETH pre-open book: 0.49 / 0.51 -> Maker jumps #1 queue at 0.50 (0% fee!)
    book_up = _sm.BookTop(bid=0.49, ask=0.51, bid_size=100.0, ask_size=100.0)
    book_dn = _sm.BookTop(bid=0.49, ask=0.51, bid_size=100.0, ask_size=100.0)

    acts_m = sm.on_book_update(win_start_ns - 80_000_000_000, book_up, book_dn)
    assert len(acts_m) == 1
    assert isinstance(acts_m[0], _sm.PlaceMakerBid)
    assert acts_m[0].outcome == "Up"
    assert acts_m[0].price == pytest.approx(0.50)

    # Simulate Maker accepted & resting
    sm.on_order_acked(
        "CID-M1", "Up", 0.50, 5.0, _sm.OrderIntent.BUILD, win_start_ns - 79_000_000_000
    )
    assert sm.active_order is not None
    # Still resting at -70s -> no duplicate submit, no cancel yet
    assert sm.on_book_update(win_start_ns - 70_000_000_000, book_up, book_dn) == []

    # At -63s (BEFORE opening 60s TWAP!): MUST cancel resting Maker bid!
    acts_c = sm.on_book_update(win_start_ns - 63_000_000_000, book_up, book_dn)
    assert len(acts_c) == 1
    assert isinstance(acts_c[0], _sm.CancelOrder)
    assert acts_c[0].client_order_id == "CID-M1"
    sm.on_order_canceled("CID-M1")
    assert sm.active_order is None

    # At -62s: High-conviction score >= 1.30 & ask <= 0.51 -> Taker FAK fallback triggers!
    acts_t = sm.on_book_update(win_start_ns - 62_000_000_000, book_up, book_dn)
    assert len(acts_t) == 1
    assert isinstance(acts_t[0], _sm.PlaceTakerBuy)
    assert acts_t[0].outcome == "Up"
    assert acts_t[0].max_price == pytest.approx(0.51)

    # After -60s TWAP starts: zero new orders allowed
    assert sm.on_book_update(win_start_ns - 55_000_000_000, book_up, book_dn) == []


def test_preopen_production_causal_boundary_last_bar_is_idx_minus_3() -> None:
    """Regression: at the production entry cutoff (t_rel = -65s) the 1m bar covering
    [T-120s, T-60s) (idx-2) MUST NOT influence the v2_5m signal; the last usable bar is
    [T-180s, T-120s) (idx-3).

    The idx-2 bar closes exactly at T-60s, i.e. 5s AFTER the hard entry cutoff
    (``preopen_mr_5m`` blocks entries at ``t_rel > -65s``). The base path below is flat,
    so the frozen-cutoff score is ~0.12 (no trade); a -3% shock inside the idx-2 bar
    would push the score to ~1.6 (> hi_cutoff) if it leaked in, flipping a no-trade into
    an "Up" trade. This test drives the REAL production path (HarMr1hTracker /
    MarketIntelHub -> PreOpenMr5mStateMachine ``_compute_score`` / ``on_book_update``),
    not a standalone helper.
    """
    base_ms = 1_796_700_000_000 - (1_796_700_000_000 % 300_000)
    n = 300
    # Flat path: every closed-bar return ~0 -> v2_5m spot score ~0.12, inside cutoffs
    bars = _make_spot_bars(n, start_ms=base_ms, start_px=100_000.0, drift_per_bar=0.0)
    # bars[298] covers [T-180s, T-120s) -> idx-3, last bar closed by T-65s
    # bars[299] covers [T-120s, T-60s)  -> idx-2, closes exactly at T-60s
    win_start_ms = base_ms + (n + 1) * _MIN_MS
    win_start_ns = win_start_ms * _NS_PER_MS

    extreme_close = bars[298].close * 0.97  # -3% one-minute shock
    b299 = bars[299]
    bars_extreme = list(bars)
    bars_extreme[299] = Closed1mBar(
        open_ms=b299.open_ms,
        open=b299.open,
        high=max(b299.high, b299.open),
        low=min(b299.low, extreme_close),
        close=extreme_close,
        volume=b299.volume,
        taker_buy_base=b299.taker_buy_base,
        quote_volume=b299.quote_volume,
    )

    def _build_sm(seed_bars: list[Closed1mBar]):
        trk = HarMr1hTracker()
        # Seed everything; the causal filters (close_ns <= ts_ns) must do the real work
        trk.seed_closed_1m_bars(seed_bars, now_ns=win_start_ns)
        params = PreOpenMr5mParams(
            symbol="BTC",
            interval_mins=5,
            signal_version="v2_5m",
            use_perp_and_peers=False,
            twap_semi_lock_probe_enabled=False,
        )
        sm = PreOpenMr5mStateMachine(
            "0xcausal_boundary",
            win_start_ns,
            win_start_ns + 300_000_000_000,
            params,
            tracker=trk,
        )
        return sm, trk

    T_MINUS_65 = win_start_ns - 65_000_000_000
    T_MINUS_60 = win_start_ns - 60_000_000_000

    sm_x, trk_x = _build_sm(bars_extreme)
    sm_n, trk_n = _build_sm(bars)

    # --- 1. Tracker causal inventory around the boundary ---------------------
    causal_m65 = trk_x._causal_bars(T_MINUS_65)
    assert causal_m65[-1].open_ms == bars[298].open_ms  # idx-3 is the last visible bar
    assert bars[299].open_ms not in {b.open_ms for b in causal_m65}  # idx-2 invisible
    causal_m60 = trk_x._causal_bars(T_MINUS_60)
    assert causal_m60[-1].open_ms == bars[299].open_ms  # idx-2 appears exactly at T-60s

    # --- 2. Intel hub causal inventory around the boundary -------------------
    hub_x = MarketIntelHub(MarketIntelConfig(enabled=True, symbol="BTC"))
    hub_x.seed_spot_bars("BTC", bars_extreme)
    hub_m65 = hub_x.causal_spot_bars("BTC", T_MINUS_65)
    assert hub_m65[-1].open_ms == bars[298].open_ms
    assert bars[299].open_ms not in {b.open_ms for b in hub_m65}
    assert hub_x.causal_spot_bars("BTC", T_MINUS_60)[-1].open_ms == bars[299].open_ms

    # --- 3. At T-65s the extreme idx-2 bar must NOT move the score -----------
    res_x_m65 = sm_x._compute_score(T_MINUS_65)
    res_n_m65 = sm_n._compute_score(T_MINUS_65)
    assert res_x_m65 is not None and res_n_m65 is not None
    assert res_x_m65.mode == res_n_m65.mode == "spot"
    assert res_x_m65.score == pytest.approx(res_n_m65.score)
    assert res_x_m65.lo_cutoff < res_x_m65.score < res_x_m65.hi_cutoff  # no trade signal
    # Same through the intel-hub-only path (tracker=None -> hub is the source)
    params = PreOpenMr5mParams(
        symbol="BTC",
        interval_mins=5,
        signal_version="v2_5m",
        use_perp_and_peers=False,
        twap_semi_lock_probe_enabled=False,
    )
    hub_n = MarketIntelHub(MarketIntelConfig(enabled=True, symbol="BTC"))
    hub_n.seed_spot_bars("BTC", bars)
    sm_hub_x = PreOpenMr5mStateMachine(
        "0xcausal_hub_x",
        win_start_ns,
        win_start_ns + 300_000_000_000,
        params,
        tracker=None,
        intel_hub=hub_x,
    )
    sm_hub_n = PreOpenMr5mStateMachine(
        "0xcausal_hub_n",
        win_start_ns,
        win_start_ns + 300_000_000_000,
        params,
        tracker=None,
        intel_hub=hub_n,
    )
    res_hub_x = sm_hub_x._compute_score(T_MINUS_65)
    res_hub_n = sm_hub_n._compute_score(T_MINUS_65)
    assert res_hub_x is not None and res_hub_n is not None
    assert res_hub_x.score == pytest.approx(res_hub_n.score)
    res_hub_x60 = sm_hub_x._compute_score(T_MINUS_60)
    res_hub_n60 = sm_hub_n._compute_score(T_MINUS_60)
    assert res_hub_x60 is not None and res_hub_n60 is not None
    assert res_hub_x60.score != pytest.approx(res_hub_n60.score)

    # --- 4. At exactly T-60s the idx-2 bar becomes visible and MUST move it --
    res_x_m60 = sm_x._compute_score(T_MINUS_60)
    res_n_m60 = sm_n._compute_score(T_MINUS_60)
    assert res_x_m60 is not None and res_n_m60 is not None
    assert res_x_m60.score != pytest.approx(res_n_m60.score)
    assert abs(res_x_m60.score - res_x_m65.score) > 0.5  # decisive shock, none leaked at -65s
    # Proof the shock is decision-relevant: once visible it resolves to an Up trade
    assert sm_x._resolve_target_side(res_x_m60) == "Up"
    assert sm_x._resolve_target_side(res_x_m65) is None

    # --- 5. Production entry path: no trade at -68s despite the future bar ---
    book_up = _sm.BookTop(bid=0.49, ask=0.50, bid_size=500.0, ask_size=500.0)
    book_dn = _sm.BookTop(bid=0.50, ask=0.51, bid_size=500.0, ask_size=500.0)
    acts_x = sm_x.on_book_update(win_start_ns - 68_000_000_000, book_up, book_dn)
    acts_n = sm_n.on_book_update(win_start_ns - 68_000_000_000, book_up, book_dn)
    assert acts_x == acts_n == []


def test_preopen_v2_5m_paper_configs_use_v2_5m_signal_and_max_ask_0_51() -> None:
    """The two 5m paper sleeves must run the production-consistent v2_5m signal with
    max_ask = entry_max_price = 0.51 (52.2495c all-in cost at the cap, theta=0.05)."""
    for rel in (
        "config/research/btc_5m_preopen_v2_paper.json",
        "config/research/eth_5m_preopen_v2_paper.json",
    ):
        cfg = json.loads(Path(rel).read_text())
        p = cfg["preopen_mr_5m"]
        assert p["signal_version"] == "v2_5m", f"{rel}: signal_version"
        assert p["use_perp_and_peers"] is True, f"{rel}: use_perp_and_peers"
        assert p["use_frozen_cutoffs"] is True, f"{rel}: use_frozen_cutoffs"
        assert p["max_ask"] == pytest.approx(0.51), f"{rel}: max_ask"
        assert cfg["entry_max_price"] == pytest.approx(0.51), f"{rel}: entry_max_price"
        assert p["hi_cutoff"] > 0.0 > p["lo_cutoff"], f"{rel}: frozen cutoffs"
        assert p["min_ask"] == pytest.approx(0.45), f"{rel}: min_ask"
