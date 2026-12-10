#!/usr/bin/env python3
"""BTC 5m Whale First-Principles Decomposition & Zero-Binance vs Binance Ablation.

Reproducible research harness covering:
  1. Simulator Artifact Audit on `whale_fit_backtest.py` (219w Dec 4-5) & Nov 29-30 (201w):
     - Exact legacy replica vs Post-Only rejection, instant-requote removal, and all-cancel latency
     - Nov 29-30 +2s clock-skew audit (shift=0 vs honest shift=+2s)
     - Empirical CLOB favorite calibration across 219w / 201w / 74w
  2. Unified Honest Latency Sweep (120ms / 600ms / 1500ms / 3000ms / 5000ms):
     - `v4.2` (3bc7032, WITH Binance) + step-by-step Binance strip ablations
     - `PurePolyStateMachine` (`src/poly_mm/pure_mm.py`, ZERO Binance)
     - Evaluated on 219w (Dec 4-5), 201w (Nov 29-30 honest), 420w Combined, and 74w (Dec 7)
  3. First-Principles Economic Decomposition of `mo-money` / `almach` / `bosona` on BTC 5m:
     - Fee wedge + 2026 Maker Rebate bps & breakeven shift
     - On-chain BTC 5m Sample-A counterparty breakdown (MID_FAV/HEAVY_FAV x MINT/SEC)
     - Multi-clip (`open/add_same/add_lower/add_higher`), `MERGE` recycling, `0_flips` vs `1+`
     - `mo-money` vs siblings `[0.50, 0.70)` timing & execution gap
  4. Real Polymarket L1/L2 Book-Native Microstructure Signatures (ZERO Binance) & L2 Queue Gap:
     - Complement symmetry (`up_bid + dn_ask == 1.00`), L2 `BID_HOLD_DEPLETE` vs `ASK_CROSS`
     - Book velocity, book-vol burst, spread, L2 imbalance, async WS desync, `15m -> 5m` align
     - L2 FIFO queue simulation (strict `ASK_CROSS` vs 100%/50%/15% queue + 5.6bp Rebate)
  5. Minimalist Pre-Submit Upgrade Ablation for `PurePolyStateMachine` on BTC 5m.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/btc5m_whale_ablation.py \\
    --json-out /tmp/btc5m_ablation.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import whale_fit_backtest as wfb  # noqa: E402

from poly_mm.config import StrategyParams  # noqa: E402
from poly_mm.db import connect as pg_connect  # noqa: E402
from poly_mm.db import resolve_dsn  # noqa: E402
from poly_mm.pricing import (  # noqa: E402
    RollingSubsampledVolEstimator,
    SpotTwapTracker,
    polymarket_taker_fee,
)
from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine  # noqa: E402
from poly_mm.state_machine import (  # noqa: E402
    Action,
    BookTop,
    CancelOrder,
    OrderIntent,
    Outcome,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowStateMachine,
)

NS_PER_SEC = 1_000_000_000
NS_PER_MS = 1_000_000
LATENCIES_MS: tuple[int, ...] = (120, 600, 1500, 3000, 5000)

DEFAULT_BINANCE_219_PATH = Path("/tmp/fp_backtest/binance_BTCUSDT_1s_full.json")
DEFAULT_GAMMA_PATH = Path("/tmp/fp_w1/gamma_markets.json")
DEFAULT_ACTIVITY_DIR = Path("/tmp/fp_w1")
DEFAULT_ONCHAIN_DIR = Path("/tmp/fp_w2")
# Recorded live-series datasets are PG schemas now. Provide DSNs via
# POLY_MM_LIVE_SERIES_DSNS (comma-separated, order: nov29, nov30) and POLY_MM_DEC7_DSN.
_LIVE_SERIES_DSNS: list[str] = [
    d for d in os.environ.get("POLY_MM_LIVE_SERIES_DSNS", "").split(",") if d.strip()
]
DEFAULT_NOV29_DSN: str | None = _LIVE_SERIES_DSNS[0] if len(_LIVE_SERIES_DSNS) > 0 else None
DEFAULT_NOV30_DSN: str | None = _LIVE_SERIES_DSNS[1] if len(_LIVE_SERIES_DSNS) > 1 else None
DEFAULT_DEC7_DSN: str | None = os.environ.get("POLY_MM_DEC7_DSN") or None

WHALE_PROXIES: dict[str, str] = {
    "mo-money": "0x32ed2e546b187ca15e2841edc82b22c713cf8ec3",
    "almach": "0x3725d52f3c252e8374999cc8617292ea2608ad88",
    "bosona": "0xc2ad03f79ca3f3c17d8c7de2612ce0c89b7d40ed",
}

V42_FALLBACK_DICT: dict[str, Any] = {
    "symbol": "BTC",
    "interval_mins": 5,
    "taker_fee_theta": 0.05,
    "clip_shares": 25.0,
    "max_net_shares": 100.0,
    "dust_shares": 1.0,
    "min_open_sec": 8.0,
    "entry_cutoff_sec": 60.0,
    "entry_cutoff_pct": 0.8,
    "entry_min_price": 0.53,
    "entry_max_price": 0.92,
    "min_fair_prob": 0.54,
    "maker_entry_edge": 0.03,
    "maker_add_edge": 0.025,
    "max_fair_overpay": -0.02,
    "max_delta_cents_per_bp": 0.0,
    "max_pyramid_cents": 0.12,
    "add_cooldown_sec": 6.0,
    "lazy_requote_max_ticks": 1,
    "lazy_requote_max_age_sec": 30.0,
    "tick_size": 0.01,
    "early_ramp_sec": 60.0,
    "early_ramp_max_inv_pct": 0.25,
    "early_ramp_override_fair_prob": 0.72,
    "pullback_throttle_inv_pct": 0.25,
    "pullback_throttle_30s_bps": 4.0,
    "cancel_on_move_enabled": True,
    "spot_shock_500ms_bps": 3.5,
    "spot_shock_1500ms_bps": 5.0,
    "spot_shock_3000ms_bps": 3.0,
    "activity_burst_ratio_cap": 1.8,
    "activity_burst_min_adverse_bps": 1.0,
    "cancel_min_edge": 0.005,
    "cancel_cooldown_ms": 2000,
    "tp_min_margin_cents": 0.1,
    "tp_max_opp_price": 0.08,
    "tp_dust_opp_price": 0.04,
    "tp_dust_min_margin_cents": 0.04,
    "tp_min_tau_sec": 30.0,
    "max_tp_cycles": 1,
    "post_tp_min_tau_sec": 240.0,
    "post_tp_max_price": 0.85,
    "soft_sl_loss_cents": 0.28,
    "soft_sl_opp_price": 0.68,
    "soft_sl_fair_prob": 0.62,
    "soft_sl_clip_multiple": 1.0,
    "soft_sl_cooldown_sec": 5.0,
    "hard_sl_loss_cents": 0.36,
    "hard_sl_opp_price": 0.72,
    "hard_sl_fair_prob": 0.66,
    "taker_slip_cap": 0.03,
    "max_flips": 0,
    "post_flip_min_fair_prob": 0.72,
    "cross_deadband_bps": 5.0,
    "max_open_crosses": 4,
    "chop_filter_enabled": False,
    "twap_window_sec": 60.0,
    "vol_lookback_sec": 900.0,
    "vol_sample_sec": 15.0,
    "vol_iv_scale": 0.8,
    "default_sigma_1m_bps": 22.0,
    "min_sigma_1m_bps": 10.0,
    "max_sigma_1m_bps": 55.0,
    "sigma_ewma_alpha": 0.15,
    "min_merge_shares": 10.0,
    "merge_poll_sec": 12.0,
    "redeem_poll_sec": 300.0,
    "min_redeem_usdc": 1.5,
}


@dataclass(slots=True)
class UnifiedWindow:
    window_id: str
    dataset: str
    start_sec: int
    end_sec: int
    winner: Outcome
    books_up: list[BookTop | None]
    books_dn: list[BookTop | None]
    spot_bars: dict[int, tuple[float, float, int]]
    prints_by_offset: dict[int, dict[Outcome, list[tuple[float, float]]]] | None = None
    spot_open_override: float | None = None


@dataclass(slots=True)
class _PendingMaker:
    cid: str
    outcome: Outcome
    price: float
    size: float
    intent: OrderIntent
    submit_off: int
    live_off: int
    accepted: bool = False
    cancel_req_off: int | None = None
    cancel_eff_off: int | None = None
    cancel_reason: str = ""


@dataclass(slots=True)
class _PendingTaker:
    cid: str
    outcome: Outcome
    shares: float
    max_price: float
    intent: OrderIntent
    submit_off: int
    exec_off: int


@dataclass(slots=True)
class WindowMetric:
    window_id: str
    traded: bool
    net_pnl: float
    total_cost: float
    total_fees: float
    total_shares: float
    maker_fills: int
    taker_fills: int
    build_maker_fills: int
    adv_inflight_fills: int
    po_rejects: int
    taker_rejects: int
    cancels: int
    tp_cycles: int
    flips: int


@dataclass(frozen=True, slots=True)
class RunSummary:
    label: str
    n_windows: int
    n_traded: int
    wr_pct: float
    total_pnl: float
    total_cost: float
    roi_pct: float
    edge_cents_per_sh: float
    max_dd: float
    maker_pct: float
    adv_inflight_pct: float
    adv_fills: int
    build_maker_fills: int
    cancels_per_win: float
    po_rejects_per_win: float
    tp_cycles: int
    flips: int


# ----------------------------------------------------------------------
# Configuration & Dataset Loaders
# ----------------------------------------------------------------------


def load_v42_params() -> StrategyParams:
    """Load exact v4.2 (`3bc7032`) BTC 5m config from git history (fallback to embedded dict)."""
    try:
        raw = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "show", "3bc7032:config/btc_5m_paper.json"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return StrategyParams.model_validate_json(raw)
    except Exception:
        return StrategyParams.model_validate(V42_FALLBACK_DICT)


def build_pure_poly_profiles() -> dict[str, PurePolyParams]:
    """Zero-Binance PurePolyStateMachine profiles for BTC 5m parity & regime evaluation."""
    sticky_54_92 = PurePolyParams.for_interval(
        5,
        order_size=25.0,
        max_net_shares=100.0,
        entry_start_sec=30.0,
        entry_cutoff_sec=60.0,
        early_ramp_sec=60.0,
        early_cap_frac=0.25,
        entry_min_price=0.54,
        entry_max_price=0.92,
        sticky_resting_bid=True,
        lazy_requote_max_ticks=4,
        min_order_rest_sec=8.0,
        min_lead_hold_sec=10.0,
        book_whipsaw_max_crosses=3,
        book_shock_cents=0.0,
        tp_max_opp_price=0.04,
        tp_min_tau_sec=30.0,
        post_tp_lockout=True,
        soft_sl_loss_cents=0.28,
        soft_sl_opp_price=0.68,
        hard_sl_loss_cents=0.36,
        hard_sl_opp_price=0.72,
        taker_slip_cap=0.04,
    )
    sticky_70_92_4c = PurePolyParams.for_interval(
        5,
        order_size=25.0,
        max_net_shares=100.0,
        entry_start_sec=45.0,
        entry_cutoff_sec=60.0,
        early_ramp_sec=0.0,
        early_cap_frac=1.0,
        entry_min_price=0.70,
        entry_max_price=0.92,
        sticky_resting_bid=True,
        lazy_requote_max_ticks=4,
        min_order_rest_sec=8.0,
        min_lead_hold_sec=10.0,
        book_whipsaw_max_crosses=2,
        book_shock_cents=0.0,
        tp_max_opp_price=0.02,
        tp_min_tau_sec=30.0,
        post_tp_lockout=True,
        soft_sl_loss_cents=0.28,
        soft_sl_opp_price=0.65,
        hard_sl_loss_cents=0.36,
        hard_sl_opp_price=0.72,
        taker_slip_cap=0.04,
    )
    sticky_70_92_1c = sticky_70_92_4c.model_copy(update={"max_net_shares": 25.0})
    canary_85_96_1c = sticky_70_92_1c.model_copy(
        update={"entry_start_sec": 30.0, "entry_min_price": 0.85, "entry_max_price": 0.96}
    )
    return {
        "PurePoly_Default5m": PurePolyParams.for_interval(5, order_size=25.0, max_net_shares=100.0),
        "PurePoly_Sticky_54_92": sticky_54_92,
        "PurePoly_Sticky_70_92_4clip": sticky_70_92_4c,
        "PurePoly_Sticky_70_92_1clip": sticky_70_92_1c,
        "PurePoly_Canary_85_96_1clip": canary_85_96_1c,
    }


def load_219w_dataset(
    spot_path: Path = DEFAULT_BINANCE_219_PATH,
    gamma_path: Path = DEFAULT_GAMMA_PATH,
    activity_dir: Path = DEFAULT_ACTIVITY_DIR,
) -> tuple[
    list[UnifiedWindow],
    dict[int, tuple[float, float, int]],
    list[wfb.WindowMarketData],
    dict[int, wfb.SpotBar],
]:
    spot_bars_raw = wfb.load_spot_bars(spot_path)
    wins_5m, _, _ = wfb._build_window_datasets(spot_bars_raw, gamma_path, activity_dir)
    all_spot: dict[int, tuple[float, float, int]] = {
        t: (b.open, b.close, b.trade_count) for t, b in spot_bars_raw.items()
    }
    out: list[UnifiedWindow] = []
    for w in wins_5m:
        w_spot = {t: all_spot[t] for t in range(w.start_sec, w.end_sec + 1) if t in all_spot}
        out.append(
            UnifiedWindow(
                window_id=w.slug,
                dataset="dec4_5_219w",
                start_sec=w.start_sec,
                end_sec=w.end_sec,
                winner=w.winner,
                books_up=list(w.books_up),
                books_dn=list(w.books_dn),
                spot_bars=w_spot,
                prints_by_offset=w.prints_by_offset,
            )
        )
    return out, all_spot, wins_5m, spot_bars_raw


def load_201w_dataset(
    book_shift_sec: int = 2,
    nov29_dsn: str | None = DEFAULT_NOV29_DSN,
    nov30_dsn: str | None = DEFAULT_NOV30_DSN,
    include_l2_sizes: bool = False,
) -> tuple[list[UnifiedWindow], dict[int, tuple[float, float, int]]]:
    win_meta: dict[str, tuple[int, int, Outcome]] = {}
    ticks_by_slug: dict[str, dict[int, tuple[BookTop, BookTop]]] = {}
    btc_1s: dict[int, tuple[float, float, int]] = {}

    for dsn in (nov29_dsn, nov30_dsn):
        if dsn is None:
            continue
        con = pg_connect(resolve_dsn(dsn))
        for slug, s_ep, e_ep, up_won in con.execute(
            "SELECT slug, start_epoch, end_epoch, up_won FROM windows "
            "WHERE symbol='BTC' AND horizon_min=5 AND up_won IS NOT NULL"
        ):
            win_meta.setdefault(slug, (int(s_ep), int(e_ep), "Up" if int(up_won) == 1 else "Down"))

        for (pl,) in con.execute(
            "SELECT payload FROM feed_events WHERE kind='spot_1s' AND symbol='BTCUSDT'"
        ):
            d = json.loads(pl)
            sec = int(d["t"] // 1000)
            btc_1s[sec] = (float(d["o"]), float(d["c"]), max(1, int(d.get("n", 50))))

        cur_books: dict[str, dict[int, tuple[BookTop, BookTop]]] = {}
        cols = (
            "slug, ts, yes_bid, yes_ask, no_bid, no_ask, yes_bids, yes_asks, no_bids, no_asks"
            if include_l2_sizes
            else "slug, ts, yes_bid, yes_ask, no_bid, no_ask"
        )
        for row in con.execute(
            f"SELECT {cols} FROM decision_tape WHERE symbol='BTC' AND horizon_min=5 ORDER BY ts"
        ):
            slug, ts_f, yb, ya, nb, na = row[:6]
            if yb is None or ya is None or nb is None or na is None:
                continue
            if include_l2_sizes:
                yb_l = json.loads(row[6]) if row[6] else []
                ya_l = json.loads(row[7]) if row[7] else []
                nb_l = json.loads(row[8]) if row[8] else []
                na_l = json.loads(row[9]) if row[9] else []
                ub_sz = float(yb_l[0][1]) if yb_l else 0.0
                ua_sz = float(ya_l[0][1]) if ya_l else 0.0
                db_sz = float(nb_l[0][1]) if nb_l else 0.0
                da_sz = float(na_l[0][1]) if na_l else 0.0
            else:
                ub_sz = ua_sz = db_sz = da_sz = 500.0
            cur_books.setdefault(slug, {})[int(ts_f)] = (
                BookTop(bid=float(yb), ask=float(ya), bid_size=ub_sz, ask_size=ua_sz),
                BookTop(bid=float(nb), ask=float(na), bid_size=db_sz, ask_size=da_sz),
            )
        for slug, bmap in cur_books.items():
            if slug not in ticks_by_slug or len(bmap) > len(ticks_by_slug[slug]):
                ticks_by_slug[slug] = bmap
        con.close()

    out: list[UnifiedWindow] = []
    for slug in sorted(win_meta.keys(), key=lambda s: win_meta[s][0]):
        bmap = ticks_by_slug.get(slug)
        if not bmap or len(bmap) < 30:
            continue
        s_ep, e_ep, winner = win_meta[slug]
        dur = e_ep - s_ep
        books_up: list[BookTop | None] = [None] * (dur + 1)
        books_dn: list[BookTop | None] = [None] * (dur + 1)
        for off in range(dur + 1):
            bk = bmap.get(s_ep + off + book_shift_sec)
            if bk is not None:
                books_up[off], books_dn[off] = bk
        first_valid = next((i for i, b in enumerate(books_up) if b is not None), 999)
        if first_valid > 100:
            continue
        w_spot = {t: btc_1s[t] for t in range(s_ep, e_ep + 1) if t in btc_1s}
        out.append(
            UnifiedWindow(
                window_id=slug,
                dataset=f"nov29_30_shift{book_shift_sec}",
                start_sec=s_ep,
                end_sec=e_ep,
                winner=winner,
                books_up=books_up,
                books_dn=books_dn,
                spot_bars=w_spot,
                prints_by_offset=None,
            )
        )
    return out, btc_1s


def load_dec7_74w_dataset(
    dec7_dsn: str | None = DEFAULT_DEC7_DSN,
) -> tuple[list[UnifiedWindow], dict[int, tuple[float, float, int]]]:
    if dec7_dsn is None:
        return [], {}
    con = pg_connect(resolve_dsn(dec7_dsn))
    winners: dict[str, Outcome] = {}
    for cid, w in con.execute(
        "SELECT DISTINCT condition_id, winner FROM window_results "
        "WHERE symbol='BTC' AND interval_mins=5 AND winner IN ('Up','Down')"
    ):
        winners[cid] = "Up" if w == "Up" else "Down"

    rows_by_cid: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    all_spot: dict[int, tuple[float, float, int]] = {}
    for row in con.execute(
        "SELECT condition_id, ts_ms, window_start_sec, window_end_sec, t_rel, "
        "btc_mid, spot_open, up_bid, up_ask, dn_bid, dn_ask "
        "FROM market_tape WHERE symbol='BTC' AND interval_mins=5 ORDER BY ts_ms"
    ):
        cid = row[0]
        if cid not in winners:
            continue
        ts_sec = int(row[1] // 1000)
        if row[5] is not None and float(row[5]) > 0.0:
            px = float(row[5])
            all_spot[ts_sec] = (px, px, 100)
        rows_by_cid[cid].append(row[1:])
    con.close()

    ordered_cids = sorted(rows_by_cid.keys(), key=lambda c: rows_by_cid[c][0][0])
    out: list[UnifiedWindow] = []
    for cid in ordered_cids:
        rows = rows_by_cid[cid]
        if len(rows) < 30 or float(rows[0][3]) > 30.0:
            continue
        s_ep = int(rows[0][1])
        e_ep = int(rows[0][2])
        dur = e_ep - s_ep
        books_up: list[BookTop | None] = [None] * (dur + 1)
        books_dn: list[BookTop | None] = [None] * (dur + 1)
        w_spot: dict[int, tuple[float, float, int]] = {}
        spot_open_ov: float | None = None
        for _ts_ms, _ws, _we, t_rel, btc_mid, s_open, ub, ua, db, da in rows:
            off = int(round(float(t_rel)))
            if 0 <= off <= dur:
                if ub is not None and ua is not None and db is not None and da is not None:
                    books_up[off] = BookTop(
                        bid=float(ub), ask=float(ua), bid_size=500.0, ask_size=500.0
                    )
                    books_dn[off] = BookTop(
                        bid=float(db), ask=float(da), bid_size=500.0, ask_size=500.0
                    )
                if btc_mid is not None and float(btc_mid) > 0.0:
                    px = float(btc_mid)
                    w_spot[s_ep + off] = (px, px, 100)
                if spot_open_ov is None and s_open is not None and float(s_open) > 0.0:
                    spot_open_ov = float(s_open)
        out.append(
            UnifiedWindow(
                window_id=cid,
                dataset="dec7_74w",
                start_sec=s_ep,
                end_sec=e_ep,
                winner=winners[cid],
                books_up=books_up,
                books_dn=books_dn,
                spot_bars=w_spot,
                prints_by_offset=None,
                spot_open_override=spot_open_ov,
            )
        )
    return out, all_spot


# ----------------------------------------------------------------------
# Unified Strictly Causal Replay Engine (v4.2 Binance & PurePoly Zero-Binance)
# ----------------------------------------------------------------------


def _latency_to_bars(lat_ms: int) -> tuple[int, int, int]:
    """Map RTT (ms) to 1s bar delays: (submit_bars, cancel_bars, taker_bars)."""
    if lat_ms <= 250:
        return 1, 0, 0
    if lat_ms <= 750:
        return 1, 1, 1
    bars = max(1, math.ceil(lat_ms / 1000.0))
    return bars, bars, bars


def _sm_reject(sm: Any, cid: str, reason: str, ts_ns: int, intent: OrderIntent) -> None:
    if hasattr(sm, "on_order_rejected"):
        sm.on_order_rejected(cid, reason, ts_ns, intent)
    else:
        sm.on_order_canceled(cid)


def _sm_accept(sm: Any, cid: str, ts_ns: int) -> None:
    if hasattr(sm, "on_order_venue_accepted"):
        sm.on_order_venue_accepted(cid, ts_ns)


def _replay_single_window(
    w: UnifiedWindow,
    engine: Literal["v42", "pure"],
    *,
    v42_params: StrategyParams | None,
    pure_params: PurePolyParams | None,
    twap: SpotTwapTracker | None,
    vol: RollingSubsampledVolEstimator | None,
    shock: wfb.Binance1sShockMonitor | None,
    lat_ms: int,
    sub_bars: int,
    cxl_bars: int,
    tkr_bars: int,
    fill_mode: Literal["strict", "bid_clear"],
    use_prints_fill: bool,
    queue_frac: float | None,
    rebate_bps: float,
    max_drop_3s: float,
    max_book_burst: float,
    block_comp_desync: bool,
    m15_map: dict[int, float] | None,
    m15_shift: int,
    extra: dict[str, int],
) -> WindowMetric:
    start_ns = w.start_sec * NS_PER_SEC
    end_ns = w.end_sec * NS_PER_SEC
    dur = w.end_sec - w.start_sec

    sm: Any
    if engine == "v42":
        assert v42_params is not None and twap is not None
        assert vol is not None and shock is not None
        sm = WindowStateMachine(
            condition_id=w.window_id,
            window_start_ns=start_ns,
            window_end_ns=end_ns,
            params=v42_params,
            vol_estimator=vol,
            shock_monitor=shock,
            twap_tracker=twap,
        )
        anc = twap.twap(end_ms=w.start_sec * 1000, window_sec=v42_params.twap_window_sec)
        if w.spot_open_override is not None and w.spot_open_override > 0.0:
            sm.set_spot_open(w.spot_open_override)
        elif anc is not None and anc > 0.0:
            sm.set_spot_open(anc)
        elif w.start_sec in w.spot_bars:
            sm.set_spot_open(w.spot_bars[w.start_sec][0])
        fee_theta = v42_params.taker_fee_theta
    else:
        assert pure_params is not None
        sm = PurePolyStateMachine(
            condition_id=w.window_id,
            window_start_ns=start_ns,
            window_end_ns=end_ns,
            params=pure_params,
        )
        fee_theta = pure_params.taker_fee_theta

    active: _PendingMaker | None = None
    pending_taker: _PendingTaker | None = None
    pending_merges: list[tuple[int, float]] = []
    order_seq = 0
    q_ahead = prev_bsz = 0.0
    up_bought = dn_bought = total_cost = reb_earned = 0.0
    build_maker_fills = adv_inflight = po_rejects = taker_rejects = cancels = 0
    mid_hist: deque[tuple[int, float]] = deque(maxlen=40)

    def _do_fill(
        oc: Outcome,
        qty: float,
        px: float,
        is_tk: bool,
        fee: float,
        ts_ns: int,
        cid: str | None,
        intent: OrderIntent,
        is_adv: bool = False,
    ) -> None:
        nonlocal up_bought, dn_bought, total_cost, reb_earned, build_maker_fills, adv_inflight
        if qty <= 0.0:
            return
        sm.on_fill(
            outcome=oc,
            qty=qty,
            price=px,
            is_taker=is_tk,
            ts_ns=ts_ns,
            fee=fee,
            client_order_id=cid,
            intent=intent,
        )
        c_fill = qty * px
        total_cost += c_fill
        if not is_tk:
            reb_earned += c_fill * (rebate_bps / 10_000.0)
        if oc == "Up":
            up_bought += qty
        else:
            dn_bought += qty
        if not is_tk and intent == OrderIntent.BUILD:
            build_maker_fills += 1
            if is_adv:
                adv_inflight += 1

    def _handle_actions(
        actions: list[Action],
        ts_ns: int,
        off: int,
        cur_sec: int,
        b_up: BookTop | None,
        b_dn: BookTop | None,
        *,
        is_spot_path: bool = False,
        bar_ret_1s_bps: float = 0.0,
    ) -> None:
        nonlocal active, pending_taker, order_seq, cancels, taker_rejects
        for act in actions:
            if isinstance(act, CancelOrder):
                if (
                    active is not None
                    and active.cid == act.client_order_id
                    and active.cancel_req_off is None
                ):
                    cancels += 1
                    active.cancel_req_off = off
                    active.cancel_reason = act.reason
                    if cxl_bars == 0 and active.accepted:
                        violent = False
                        if is_spot_path:
                            adv_1s = -bar_ret_1s_bps if active.outcome == "Up" else bar_ret_1s_bps
                            violent = lat_ms >= wfb._deterministic_sweep_time_ms(adv_1s)
                        if violent and b_up is not None and b_dn is not None:
                            ob = b_up if active.outcome == "Up" else b_dn
                            print_hit = False
                            if use_prints_fill and w.prints_by_offset is not None:
                                sp = w.prints_by_offset.get(off, {}).get(active.outcome, [])
                                print_hit = any(px <= active.price + 1e-9 for px, _ in sp)
                            book_hit = ob.ask <= active.price + 1e-9 or (
                                fill_mode == "bid_clear" and ob.bid < active.price - 1e-9
                            )
                            if print_hit or book_hit:
                                _do_fill(
                                    active.outcome,
                                    active.size,
                                    active.price,
                                    False,
                                    0.0,
                                    ts_ns,
                                    active.cid,
                                    active.intent,
                                    is_adv=True,
                                )
                                active = None
                                continue
                        sm.on_order_canceled(active.cid)
                        active = None
                    else:
                        anchor = max(off, active.live_off)
                        active.cancel_eff_off = anchor + cxl_bars
            elif isinstance(act, PlaceMakerBid):
                if act.intent == OrderIntent.BUILD and b_up is not None and b_dn is not None:
                    skip = False
                    m_up = 0.25 * (b_up.bid + b_up.ask + 2.0 - b_dn.bid - b_dn.ask)
                    if block_comp_desync and (
                        abs(b_up.bid + b_dn.ask - 1.0) >= 0.009
                        or abs(b_up.ask + b_dn.bid - 1.0) >= 0.009
                    ):
                        skip = True
                    if not skip and max_drop_3s > 0.0 and len(mid_hist) >= 2:
                        ref = next((m for o2, m in mid_hist if off - o2 <= 3), mid_hist[0][1])
                        side_d3 = (m_up - ref) if act.outcome == "Up" else (ref - m_up)
                        if side_d3 <= -max_drop_3s + 1e-9:
                            skip = True
                    if not skip and max_book_burst > 0.0 and len(mid_hist) >= 10:
                        arr = list(mid_hist)
                        v5 = sum(
                            abs(arr[j][1] - arr[j - 1][1])
                            for j in range(max(1, len(arr) - 5), len(arr))
                        )
                        v30 = sum(abs(arr[j][1] - arr[j - 1][1]) for j in range(1, len(arr)))
                        vr = (v30 / max(1, len(arr) - 1)) * 5.0
                        if vr > 1e-4 and (v5 / vr) >= max_book_burst:
                            skip = True
                    if not skip and m15_map is not None:
                        m15 = m15_map.get(cur_sec + m15_shift) or m15_map.get(
                            cur_sec + m15_shift - 1
                        )
                        if m15 is not None:
                            m15_s = m15 if act.outcome == "Up" else (1.0 - m15)
                            if m15_s < 0.50:
                                skip = True
                    if skip:
                        extra["presub_blocked"] += 1
                        continue
                order_seq += 1
                cid = f"M-{w.start_sec}-{order_seq}"
                sm.on_order_acked(cid, act.outcome, act.price, act.size, act.intent, ts_ns)
                active = _PendingMaker(
                    cid=cid,
                    outcome=act.outcome,
                    price=act.price,
                    size=act.size,
                    intent=act.intent,
                    submit_off=off,
                    live_off=off + sub_bars,
                )
            elif isinstance(act, PlaceTakerBuy):
                order_seq += 1
                cid = f"T-{w.start_sec}-{order_seq}"
                sm.on_taker_submitted(cid, ts_ns, shares=act.shares, intent=act.intent)
                if tkr_bars == 0 and b_up is not None and b_dn is not None:
                    ob = b_up if act.outcome == "Up" else b_dn
                    if 0.0 < ob.ask <= act.max_price + 1e-9:
                        fee = polymarket_taker_fee(act.shares, ob.ask, fee_theta)
                        _do_fill(act.outcome, act.shares, ob.ask, True, fee, ts_ns, cid, act.intent)
                    else:
                        taker_rejects += 1
                        _sm_reject(sm, cid, "fak_no_match", ts_ns, act.intent)
                else:
                    pending_taker = _PendingTaker(
                        cid=cid,
                        outcome=act.outcome,
                        shares=act.shares,
                        max_price=act.max_price,
                        intent=act.intent,
                        submit_off=off,
                        exec_off=off + tkr_bars,
                    )
            elif isinstance(act, RequestMerge):
                pending_merges.append((off + 15, act.matched_shares))

    for off in range(dur + 1):
        t = w.start_sec + off
        b_up = w.books_up[off]
        b_dn = w.books_dn[off]
        ts_book_ns = (t * 1000 + 999) * NS_PER_MS + 200_000

        if pending_merges:
            still: list[tuple[int, float]] = []
            for roff, msh in pending_merges:
                if off >= roff:
                    sm.on_merge_confirmed(msh)
                else:
                    still.append((roff, msh))
            pending_merges = still

        if active is not None:
            if active.cancel_eff_off is not None and off >= active.cancel_eff_off:
                sm.on_order_canceled(active.cid)
                active = None
            elif not active.accepted and off >= active.live_off:
                if b_up is not None and b_dn is not None:
                    ob = b_up if active.outcome == "Up" else b_dn
                    if active.price >= ob.ask - 1e-9:
                        po_rejects += 1
                        _sm_reject(sm, active.cid, "post_only_cross", ts_book_ns, active.intent)
                        active = None
                    else:
                        active.accepted = True
                        _sm_accept(sm, active.cid, ts_book_ns)
                        if queue_frac is not None:
                            at_bid = abs(ob.bid - active.price) < 1e-9
                            q_ahead = (ob.bid_size * queue_frac) if at_bid else 0.0
                            prev_bsz = ob.bid_size if at_bid else 0.0
                else:
                    active.accepted = True
                    _sm_accept(sm, active.cid, ts_book_ns)

        if engine == "v42" and shock is not None:
            sbar = w.spot_bars.get(t)
            if sbar is not None:
                o, c, tc = sbar
                bar_ret = ((c - o) / o * 10_000.0) if o > 0.0 else 0.0
                ts_500 = (t * 1000 + 500) * NS_PER_MS
                shock.set_next_trade_count(max(1, tc // 2))
                _handle_actions(
                    sm.on_spot_tick(o, ts_500),
                    ts_500,
                    off,
                    t,
                    b_up,
                    b_dn,
                    is_spot_path=True,
                    bar_ret_1s_bps=bar_ret,
                )
                ts_999 = (t * 1000 + 999) * NS_PER_MS
                shock.set_next_trade_count(tc)
                _handle_actions(
                    sm.on_spot_tick(c, ts_999),
                    ts_999,
                    off,
                    t,
                    b_up,
                    b_dn,
                    is_spot_path=True,
                    bar_ret_1s_bps=bar_ret,
                )

        if (
            active is not None
            and active.accepted
            and b_up is not None
            and b_dn is not None
            and off < dur
        ):
            ob = b_up if active.outcome == "Up" else b_dn
            filled_qty = 0.0
            if use_prints_fill and w.prints_by_offset is not None:
                sp = w.prints_by_offset.get(off, {}).get(active.outcome, [])
                avail = sum(sz for px, sz in sp if px <= active.price + 1e-9)
                if avail > 0.0:
                    filled_qty += min(active.size, avail)
            rem = active.size - filled_qty
            crossed = ob.ask <= active.price + 1e-9 or (
                fill_mode == "bid_clear" and ob.bid < active.price - 1e-9
            )
            if rem > 1e-6 and crossed:
                filled_qty += rem
                extra["sweep_fills"] += 1
            elif rem > 1e-6 and queue_frac is not None:
                if ob.bid < active.price - 1e-9:
                    filled_qty += rem
                    extra["sweep_fills"] += 1
                elif abs(ob.bid - active.price) < 1e-9:
                    if prev_bsz > ob.bid_size:
                        q_ahead -= prev_bsz - ob.bid_size
                    prev_bsz = ob.bid_size
                    if q_ahead <= 0.0:
                        filled_qty += rem
                        extra["queue_fills"] += 1
                else:
                    prev_bsz = 0.0
            if filled_qty > 0.0:
                is_adv = active.cancel_req_off is not None
                _do_fill(
                    active.outcome,
                    filled_qty,
                    active.price,
                    False,
                    0.0,
                    ts_book_ns,
                    active.cid,
                    active.intent,
                    is_adv=is_adv,
                )
                if active.size - filled_qty <= 1e-6:
                    active = None
                else:
                    active.size -= filled_qty

        if (
            pending_taker is not None
            and off >= pending_taker.exec_off
            and b_up is not None
            and b_dn is not None
        ):
            ob = b_up if pending_taker.outcome == "Up" else b_dn
            if 0.0 < ob.ask <= pending_taker.max_price + 1e-9:
                fee = polymarket_taker_fee(pending_taker.shares, ob.ask, fee_theta)
                _do_fill(
                    pending_taker.outcome,
                    pending_taker.shares,
                    ob.ask,
                    True,
                    fee,
                    ts_book_ns,
                    pending_taker.cid,
                    pending_taker.intent,
                )
            else:
                taker_rejects += 1
                _sm_reject(sm, pending_taker.cid, "fak_no_match", ts_book_ns, pending_taker.intent)
            pending_taker = None

        if b_up is not None and b_dn is not None:
            m_up = 0.25 * (b_up.bid + b_up.ask + 2.0 - b_dn.bid - b_dn.ask)
            mid_hist.append((off, m_up))
            _handle_actions(
                sm.on_book_update(ts_book_ns, b_up, b_dn), ts_book_ns, off, t, b_up, b_dn
            )

    payout = (sm.up_shares if w.winner == "Up" else sm.dn_shares) + sm.merged_shares
    net_pnl = payout - total_cost - sm.total_fees + reb_earned
    return WindowMetric(
        window_id=w.window_id,
        traded=total_cost > 1e-9,
        net_pnl=net_pnl,
        total_cost=total_cost,
        total_fees=sm.total_fees,
        total_shares=up_bought + dn_bought,
        maker_fills=sm.maker_fills,
        taker_fills=sm.taker_fills,
        build_maker_fills=build_maker_fills,
        adv_inflight_fills=adv_inflight,
        po_rejects=po_rejects,
        taker_rejects=taker_rejects,
        cancels=cancels,
        tp_cycles=sm.tp_cycles,
        flips=sm.flips,
    )


def run_unified_replay(
    windows: list[UnifiedWindow],
    all_spot: dict[int, tuple[float, float, int]],
    engine: Literal["v42", "pure"],
    *,
    v42_params: StrategyParams | None = None,
    pure_params: PurePolyParams | None = None,
    lat_ms: int = 120,
    fill_mode: Literal["strict", "bid_clear"] = "strict",
    use_prints_fill: bool = True,
    queue_frac: float | None = None,
    rebate_bps: float = 0.0,
    max_drop_3s: float = 0.0,
    max_book_burst: float = 0.0,
    block_comp_desync: bool = False,
    m15_map: dict[int, float] | None = None,
    m15_shift: int = 0,
) -> tuple[list[WindowMetric], dict[str, int]]:
    """Run strictly causal replay for WindowStateMachine or PurePolyStateMachine."""
    sub_bars, cxl_bars, tkr_bars = _latency_to_bars(lat_ms)

    twap: SpotTwapTracker | None = None
    vol: RollingSubsampledVolEstimator | None = None
    shock: wfb.Binance1sShockMonitor | None = None
    if engine == "v42":
        assert v42_params is not None
        twap = SpotTwapTracker(window_sec=max(1.0, v42_params.twap_window_sec))
        vol = RollingSubsampledVolEstimator(
            default_sigma_1m_bps=v42_params.default_sigma_1m_bps,
            lookback_sec=v42_params.vol_lookback_sec,
            sample_sec=v42_params.vol_sample_sec,
            iv_scale=v42_params.vol_iv_scale,
            min_sigma_1m_bps=v42_params.min_sigma_1m_bps,
            max_sigma_1m_bps=v42_params.max_sigma_1m_bps,
        )
        shock = wfb.Binance1sShockMonitor(cross_deadband_bps=v42_params.cross_deadband_bps)
        if windows:
            first_s = windows[0].start_sec
            for sec in range(first_s - 2100, first_s):
                bar = all_spot.get(sec)
                if bar is not None:
                    o, c, tc = bar
                    twap.update(o, sec * 1000 + 500)
                    vol.update(o, sec * 1000 + 500)
                    shock.set_next_trade_count(max(1, tc // 2))
                    shock.update(o, sec * 1000 + 500, count_open_crosses=False)
                    twap.update(c, sec * 1000 + 999)
                    vol.update(c, sec * 1000 + 999)
                    shock.set_next_trade_count(tc)
                    shock.update(c, sec * 1000 + 999, count_open_crosses=False)

    last_fed_sec = (windows[0].start_sec - 1) if windows else 0
    results: list[WindowMetric] = []
    extra = {"queue_fills": 0, "sweep_fills": 0, "presub_blocked": 0}

    for w in windows:
        if (
            engine == "v42"
            and twap is not None
            and vol is not None
            and shock is not None
            and w.start_sec > last_fed_sec + 1
        ):
            for sec in range(last_fed_sec + 1, w.start_sec):
                bar = all_spot.get(sec)
                if bar is not None:
                    o, c, tc = bar
                    twap.update(o, sec * 1000 + 500)
                    vol.update(o, sec * 1000 + 500)
                    shock.set_next_trade_count(max(1, tc // 2))
                    shock.update(o, sec * 1000 + 500, count_open_crosses=False)
                    twap.update(c, sec * 1000 + 999)
                    vol.update(c, sec * 1000 + 999)
                    shock.set_next_trade_count(tc)
                    shock.update(c, sec * 1000 + 999, count_open_crosses=False)

        results.append(
            _replay_single_window(
                w,
                engine,
                v42_params=v42_params,
                pure_params=pure_params,
                twap=twap,
                vol=vol,
                shock=shock,
                lat_ms=lat_ms,
                sub_bars=sub_bars,
                cxl_bars=cxl_bars,
                tkr_bars=tkr_bars,
                fill_mode=fill_mode,
                use_prints_fill=use_prints_fill,
                queue_frac=queue_frac,
                rebate_bps=rebate_bps,
                max_drop_3s=max_drop_3s,
                max_book_burst=max_book_burst,
                block_comp_desync=block_comp_desync,
                m15_map=m15_map,
                m15_shift=m15_shift,
                extra=extra,
            )
        )
        last_fed_sec = w.end_sec
    return results, extra


def summarize(label: str, metrics: list[WindowMetric]) -> RunSummary:
    trd = [m for m in metrics if m.traded]
    n_w = len(metrics)
    n_t = len(trd)
    wins = sum(1 for m in trd if m.net_pnl > 1e-9)
    pnl = sum(m.net_pnl for m in trd)
    cost = sum(m.total_cost for m in trd)
    sh = sum(m.total_shares for m in trd)
    eq = pk = dd = 0.0
    for m in trd:
        eq += m.net_pnl
        pk = max(pk, eq)
        dd = max(dd, pk - eq)
    mk = sum(m.maker_fills for m in metrics)
    tk = sum(m.taker_fills for m in metrics)
    bmk = sum(m.build_maker_fills for m in metrics)
    adv = sum(m.adv_inflight_fills for m in metrics)
    cxl = sum(m.cancels for m in metrics)
    po = sum(m.po_rejects for m in metrics)
    return RunSummary(
        label=label,
        n_windows=n_w,
        n_traded=n_t,
        wr_pct=(wins / n_t * 100.0) if n_t else 0.0,
        total_pnl=pnl,
        total_cost=cost,
        roi_pct=(pnl / cost * 100.0) if cost > 1e-9 else 0.0,
        edge_cents_per_sh=(pnl / sh * 100.0) if sh > 1e-9 else 0.0,
        max_dd=dd,
        maker_pct=(mk / (mk + tk) * 100.0) if (mk + tk) else 0.0,
        adv_inflight_pct=(adv / bmk * 100.0) if bmk else 0.0,
        adv_fills=adv,
        build_maker_fills=bmk,
        cancels_per_win=cxl / max(1, n_w),
        po_rejects_per_win=po / max(1, n_w),
        tp_cycles=sum(m.tp_cycles for m in metrics),
        flips=sum(m.flips for m in metrics),
    )


def fmt_summary(s: RunSummary) -> str:
    return (
        f"{s.label:36s} | {s.n_traded:3d}/{s.n_windows:3d} WR={s.wr_pct:5.1f}% | "
        f"PnL=${s.total_pnl:+8.2f} ROI={s.roi_pct:+6.2f}% Edge={s.edge_cents_per_sh:+5.2f}c | "
        f"DD=${s.max_dd:6.2f} | Mk={s.maker_pct:5.1f}% Adv={s.adv_inflight_pct:5.1f}%"
        f"({s.adv_fills:3d}/{s.build_maker_fills:4d}) Cxl/w={s.cancels_per_win:4.1f} "
        f"PO/w={s.po_rejects_per_win:4.2f} TP={s.tp_cycles:3d} Flp={s.flips:3d}"
    )


# ----------------------------------------------------------------------
# Audit Modules (Sections 1-5)
# ----------------------------------------------------------------------


def run_simulator_artifact_audit(
    v42: StrategyParams,
    raw_w5: list[wfb.WindowMarketData],
    raw_spot: dict[int, wfb.SpotBar],
    w219: list[UnifiedWindow],
    s219: dict[int, tuple[float, float, int]],
    w201_s0: list[UnifiedWindow],
    w201_s2: list[UnifiedWindow],
    s201: dict[int, tuple[float, float, int]],
    w74: list[UnifiedWindow],
) -> dict[str, Any]:
    print("\n" + "=" * 88)
    print("SECTION 1: SIMULATOR ARTIFACT AUDIT (whale_fit_backtest.py 219w & Nov 29-30 201w)")
    print("=" * 88)
    out: dict[str, Any] = {"legacy_219w": {}, "clock_skew_201w": {}, "calibration": {}}

    for lms in (120, 600):
        res = wfb.run_replay(
            raw_w5, raw_spot, v42, cancel_latency_ms=lms, track_behavioral_fit=False
        )
        pnl = sum(r.net_pnl for r in res)
        cost = sum(r.total_cost for r in res)
        adv = sum(r.adverse_inflight_fills for r in res)
        mk = sum(r.maker_fills for r in res)
        honest_m, _ = run_unified_replay(w219, s219, "v42", v42_params=v42, lat_ms=lms)
        hs = summarize(f"Honest v4.2 @{lms}ms", honest_m)
        out["legacy_219w"][str(lms)] = {
            "legacy_pnl": round(pnl, 2),
            "legacy_roi_pct": round(pnl / max(1e-9, cost) * 100.0, 2),
            "legacy_mk": mk,
            "legacy_adv": adv,
            "honest_pnl": round(hs.total_pnl, 2),
            "honest_roi_pct": round(hs.roi_pct, 2),
            "honest_po_per_win": round(hs.po_rejects_per_win, 2),
            "honest_adv_pct": round(hs.adv_inflight_pct, 1),
        }
        print(
            f"  219w v4.2 @{lms:3d}ms | LEGACY: PnL=${pnl:+8.2f} "
            f"({pnl / cost * 100:+5.2f}%, Mk={mk}, Adv={adv}) -> HONEST: "
            f"PnL=${hs.total_pnl:+8.2f} ({hs.roi_pct:+5.2f}%, "
            f"PO/w={hs.po_rejects_per_win:.2f}, Adv={hs.adv_inflight_pct:.1f}%)"
        )

    print("\n--- 201w Nov 29-30 Clock-Skew Audit (v4.2 shift=0 vs Honest shift=+2s) ---")
    for sh_lbl, wins in (("shift0_buggy", w201_s0), ("shift2_honest", w201_s2)):
        out["clock_skew_201w"][sh_lbl] = {}
        for lms in LATENCIES_MS:
            ms, _ = run_unified_replay(wins, s201, "v42", v42_params=v42, lat_ms=lms)
            sm = summarize(f"201w {sh_lbl} @{lms}ms", ms)
            out["clock_skew_201w"][sh_lbl][str(lms)] = asdict(sm)
            print(" ", fmt_summary(sm))

    print("\n--- Empirical CLOB Calibration (t_rel in [45, 240], WR - fav_bid in cents) ---")
    for name, wins in (
        ("Dec4-5_219w_SynthPrint", w219),
        ("Nov29-30_201w_RealL1", w201_s2),
        ("Dec7_74w_RealL1", w74),
    ):
        buckets: dict[str, list[tuple[float, float]]] = {
            "50-60": [],
            "60-70": [],
            "70-80": [],
            "80-85": [],
            "85-92": [],
            "92-97": [],
        }
        for w in wins:
            for off in range(45, 241):
                bu, bd = w.books_up[off], w.books_dn[off]
                if not bu or not bd:
                    continue
                side: Outcome = "Up" if bu.bid >= bd.bid else "Down"
                pb = bu.bid if side == "Up" else bd.bid
                win_f = 1.0 if side == w.winner else 0.0
                for k, (lo, hi) in (
                    ("50-60", (0.50, 0.60)),
                    ("60-70", (0.60, 0.70)),
                    ("70-80", (0.70, 0.80)),
                    ("80-85", (0.80, 0.85)),
                    ("85-92", (0.85, 0.92)),
                    ("92-97", (0.92, 0.97)),
                ):
                    if lo <= pb < hi:
                        buckets[k].append((pb, win_f))
                        break
        parts: list[str] = []
        out["calibration"][name] = {}
        for k, arr in buckets.items():
            if not arr:
                continue
            mp = statistics.mean(x[0] for x in arr)
            wr = statistics.mean(x[1] for x in arr)
            edge_c = (wr - mp) * 100.0
            out["calibration"][name][k] = {"n": len(arr), "edge_c": round(edge_c, 2)}
            parts.append(f"{k}:{edge_c:+5.2f}c")
        print(f"  {name:24s} | " + " | ".join(parts))
    return out


def run_latency_sweep_ablation(
    v42: StrategyParams,
    pure_profiles: dict[str, PurePolyParams],
    w219: list[UnifiedWindow],
    s219: dict[int, tuple[float, float, int]],
    w201: list[UnifiedWindow],
    s201: dict[int, tuple[float, float, int]],
    w74: list[UnifiedWindow],
    s74: dict[int, tuple[float, float, int]],
) -> dict[str, Any]:
    print("\n" + "=" * 88)
    print("SECTION 2: UNIFIED LATENCY-SWEEP ABLATION (120 / 600 / 1500 / 3000 / 5000ms)")
    print("=" * 88)
    v42_no_com = v42.model_copy(update={"cancel_on_move_enabled": False})
    v42_no_fair = v42.model_copy(
        update={
            "max_fair_overpay": 0.50,
            "min_fair_prob": 0.0,
            "early_ramp_override_fair_prob": 1.0,
        }
    )
    v42_strip = v42.model_copy(
        update={
            "cancel_on_move_enabled": False,
            "max_fair_overpay": 0.50,
            "min_fair_prob": 0.0,
            "early_ramp_override_fair_prob": 1.0,
            "pullback_throttle_30s_bps": 0.0,
            "soft_sl_fair_prob": 0.0,
            "hard_sl_fair_prob": 0.0,
            "max_open_crosses": 999,
        }
    )
    configs: list[
        tuple[str, Literal["v42", "pure"], StrategyParams | None, PurePolyParams | None]
    ] = [
        ("v4.2_Binance", "v42", v42, None),
        ("v4.2_no_CoM", "v42", v42_no_com, None),
        ("v4.2_no_FairGate", "v42", v42_no_fair, None),
        ("v4.2_ZeroBinance_Strip", "v42", v42_strip, None),
    ] + [(k, "pure", None, p) for k, p in pure_profiles.items()]

    out: dict[str, Any] = {"219w": {}, "201w": {}, "420w_combined": {}, "74w_dec7": {}}
    m219_cache: dict[tuple[str, int], list[WindowMetric]] = {}
    m201_cache: dict[tuple[str, int], list[WindowMetric]] = {}

    for ds_key, ds_title, wins, smap, use_pr in (
        ("219w", "219w Dec 4-5 (Synth+Print CLOB, Honest Latency)", w219, s219, True),
        ("201w", "201w Nov 29-30 (Real L1 CLOB, Honest shift=+2s)", w201, s201, False),
        ("74w_dec7", "74w Dec 7 (Real L1 CLOB, Synced btc_mid)", w74, s74, False),
    ):
        print(f"\n--- {ds_title} ---")
        for cname, eng, vp, pp in configs:
            out[ds_key][cname] = {}
            for lms in LATENCIES_MS:
                ms, _ = run_unified_replay(
                    wins,
                    smap,
                    eng,
                    v42_params=vp,
                    pure_params=pp,
                    lat_ms=lms,
                    use_prints_fill=use_pr,
                )
                if ds_key == "219w":
                    m219_cache[(cname, lms)] = ms
                elif ds_key == "201w":
                    m201_cache[(cname, lms)] = ms
                sm = summarize(f"{cname} @{lms}ms", ms)
                out[ds_key][cname][str(lms)] = asdict(sm)
                print(" ", fmt_summary(sm))

    print("\n--- 420w Combined Benchmark (219w Dec 4-5 + 201w Nov 29-30, Honest Latency) ---")
    for cname, _, _, _ in configs:
        out["420w_combined"][cname] = {}
        for lms in LATENCIES_MS:
            comb = m219_cache[(cname, lms)] + m201_cache[(cname, lms)]
            sm = summarize(f"{cname} @{lms}ms", comb)
            out["420w_combined"][cname][str(lms)] = asdict(sm)
            print(" ", fmt_summary(sm))
    return out


def run_whale_economics_audit(
    gamma_path: Path = DEFAULT_GAMMA_PATH,
    activity_dir: Path = DEFAULT_ACTIVITY_DIR,
    onchain_dir: Path = DEFAULT_ONCHAIN_DIR,
) -> dict[str, Any]:
    print("\n" + "=" * 88)
    print("SECTION 3: FIRST-PRINCIPLES 3-WHALE BTC 5m ECONOMIC DECOMPOSITION")
    print("=" * 88)
    gamma = json.loads(gamma_path.read_text(encoding="utf-8"))

    def parse_winner(slug: str) -> Outcome | None:
        m = gamma.get(slug)
        if not m:
            return None
        op = (
            json.loads(m["outcomePrices"])
            if isinstance(m["outcomePrices"], str)
            else m["outcomePrices"]
        )
        oc = json.loads(m["outcomes"]) if isinstance(m["outcomes"], str) else m["outcomes"]
        if float(op[0]) > 0.99:
            return "Up" if str(oc[0]).lower() == "up" else "Down"
        if float(op[1]) > 0.99:
            return "Up" if str(oc[1]).lower() == "up" else "Down"
        return None

    out: dict[str, Any] = {"wallets": {}, "onchain_sample_a_5m": {}}
    for w in ("mo-money", "almach", "bosona"):
        acts = json.loads((activity_dir / f"activity_{w}.json").read_text(encoding="utf-8"))
        tot_usdc = sum(float(a["usdc_size"]) for a in acts if a.get("type") == "TRADE")
        btc5_tr = [
            a
            for a in acts
            if a.get("type") == "TRADE" and str(a.get("slug", "")).startswith("btc-updown-5m-")
        ]
        btc5_mg = [
            a
            for a in acts
            if a.get("type") == "MERGE" and str(a.get("slug", "")).startswith("btc-updown-5m-")
        ]
        mk_reb = sum(float(a["usdc_size"]) for a in acts if a.get("type") == "MAKER_REBATE")
        tk_reb = sum(float(a["usdc_size"]) for a in acts if a.get("type") == "TAKER_REBATE")
        btc5_usdc = sum(float(a["usdc_size"]) for a in btc5_tr)
        mg_usdc = sum(float(a["usdc_size"]) for a in btc5_mg)

        by_slug: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for a in btc5_tr:
            by_slug[str(a["slug"])].append(a)

        flips: dict[str, list[float]] = defaultdict(list)
        flip_cost: dict[str, float] = defaultdict(float)
        adds: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        b50_trel: list[float] = []
        b50_pnl = b50_cost = tot_pnl = tot_cost = 0.0
        n_set = 0

        for slug, trades in by_slug.items():
            win = parse_winner(slug)
            if win is None:
                continue
            t0 = int(slug.split("-")[-1])
            trades.sort(key=lambda x: (int(x["timestamp"]), str(x.get("transaction_hash", ""))))
            up_sh = dn_sh = up_c = dn_c = 0.0
            prev_dom: Outcome | None = None
            dom_flips = 0
            last_px: float | None = None

            for tr in trades:
                oc: Outcome = "Up" if str(tr["outcome"]).lower() == "up" else "Down"
                px = float(tr["price"])
                sz = float(tr["size"])
                c = px * sz
                pnl_leg = sz * ((1.0 if oc == win else 0.0) - px)
                t_rel = max(0, int(tr["timestamp"]) - 2 - t0)
                if 0.50 <= px < 0.70:
                    b50_trel.append(float(t_rel))
                    b50_pnl += pnl_leg
                    b50_cost += c

                net_b = up_sh - dn_sh
                cur_dom: Outcome | None = (
                    "Up" if net_b > 1.0 else ("Down" if net_b < -1.0 else None)
                )
                if cur_dom is not None and oc == cur_dom and px >= 0.50:
                    if last_px is not None:
                        k = (
                            "add_higher"
                            if px > last_px + 0.005
                            else ("add_lower" if px < last_px - 0.005 else "add_same")
                        )
                        adds[k][0] += sz
                        adds[k][1] += c
                        adds[k][2] += pnl_leg
                    last_px = px
                elif cur_dom is None and px >= 0.50:
                    adds["open"][0] += sz
                    adds["open"][1] += c
                    adds["open"][2] += pnl_leg
                    last_px = px

                if oc == "Up":
                    up_sh += sz
                    up_c += c
                else:
                    dn_sh += sz
                    dn_c += c
                net_a = up_sh - dn_sh
                new_dom: Outcome | None = (
                    "Up" if net_a > 1.0 else ("Down" if net_a < -1.0 else None)
                )
                if prev_dom is not None and new_dom is not None and new_dom != prev_dom:
                    dom_flips += 1
                if new_dom is not None:
                    prev_dom = new_dom

            wpnl = (up_sh if win == "Up" else dn_sh) - (up_c + dn_c)
            wcost = up_c + dn_c
            tot_pnl += wpnl
            tot_cost += wcost
            n_set += 1
            fk = "0_flips" if dom_flips == 0 else ("1_flip" if dom_flips == 1 else "2+_flips")
            flips[fk].append(wpnl)
            flip_cost[fk] += wcost

        w_info = {
            "windows": n_set,
            "btc5_vol": round(btc5_usdc, 2),
            "btc5_vol_pct": round(btc5_usdc / max(1e-9, tot_usdc) * 100.0, 1),
            "settled_pnl": round(tot_pnl, 2),
            "settled_roi_pct": round(tot_pnl / max(1e-9, tot_cost) * 100.0, 2),
            "merged_usdc": round(mg_usdc, 2),
            "merged_pct": round(mg_usdc / max(1e-9, btc5_usdc) * 100.0, 1),
            "daily_maker_rebate": round(mk_reb, 2),
            "daily_taker_rebate": round(tk_reb, 2),
            "band_50_70_pnl": round(b50_pnl, 2),
            "band_50_70_roi_pct": round(b50_pnl / max(1e-9, b50_cost) * 100.0, 2),
            "band_50_70_med_t_rel": round(statistics.median(b50_trel), 1) if b50_trel else 0.0,
            "flips": {
                fk: {
                    "n": len(flips[fk]),
                    "cost": round(flip_cost[fk], 2),
                    "pnl": round(sum(flips[fk]), 2),
                    "roi_pct": round(sum(flips[fk]) / max(1e-9, flip_cost[fk]) * 100.0, 2),
                }
                for fk in ("0_flips", "1_flip", "2+_flips")
            },
            "adds": {
                ak: {
                    "shares": round(adds[ak][0], 1),
                    "cost": round(adds[ak][1], 2),
                    "pnl": round(adds[ak][2], 2),
                    "roi_pct": round(adds[ak][2] / max(1e-9, adds[ak][1]) * 100.0, 2),
                }
                for ak in ("open", "add_same", "add_lower", "add_higher")
            },
        }
        out["wallets"][w] = w_info
        flp_loss = w_info["flips"]["1_flip"]["pnl"] + w_info["flips"]["2+_flips"]["pnl"]
        print(
            f"  [{w:8s}] {n_set}w | Vol=${btc5_usdc:,.0f} ({w_info['btc5_vol_pct']}%) | "
            f"PnL=${tot_pnl:+,.1f} ({w_info['settled_roi_pct']:+.2f}%) | "
            f"Merge={w_info['merged_pct']}% | [0.50,0.70): ${b50_pnl:+,.0f} "
            f"(t_med={w_info['band_50_70_med_t_rel']:.0f}s) | "
            f"0flp=${w_info['flips']['0_flips']['pnl']:+,.0f} vs 1+flp=${flp_loss:+,.0f}"
        )

    # On-chain Sample A BTC 5m counterparty breakdown
    dec_path = onchain_dir / "decoded_onchain_txs.json"
    if dec_path.exists():
        dec_raw = json.loads(dec_path.read_text(encoding="utf-8"))
        tx_to_acts: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for w, proxy in WHALE_PROXIES.items():
            ap = onchain_dir / f"activity_{w}.json"
            if not ap.exists():
                continue
            for a in json.loads(ap.read_text(encoding="utf-8")):
                if a.get("type") == "TRADE":
                    a["_proxy"] = proxy
                    tx_to_acts[str(a.get("transaction_hash", "")).lower()].append(a)

        buckets: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
        for tx_hash, info in dec_raw["decoded"].items():
            if not info.get("in_sample_a"):
                continue
            mtype = "MINT_MATCH" if info.get("has_split") else "SECONDARY"
            taker = str(info.get("taker", "")).lower()
            for a in tx_to_acts.get(tx_hash.lower(), []):
                slug = str(a.get("slug", ""))
                if not slug.startswith("btc-updown-5m-"):
                    continue
                win = parse_winner(slug)
                if win is None:
                    continue
                oc: Outcome = "Up" if str(a.get("outcome", "")).lower() == "up" else "Down"
                px, sh, usdc = float(a["price"]), float(a["size"]), float(a["usdc_size"])
                if a["_proxy"] == taker:
                    continue
                pnl = sh * ((1.0 if oc == win else 0.0) - px)
                cp_fee = sh * 0.05 * px * (1.0 - px)
                band = (
                    "TP_DUST(<0.15)"
                    if px < 0.15
                    else (
                        "DOG(0.15-0.50)"
                        if px < 0.50
                        else ("MID_FAV(0.50-0.75)" if px < 0.75 else "HVY_FAV(>=0.75)")
                    )
                )
                buckets["ALL_MAKER"].append((sh, usdc, pnl, cp_fee))
                buckets[f"MK_{mtype}"].append((sh, usdc, pnl, cp_fee))
                buckets[f"MK_{band}_{mtype}"].append((sh, usdc, pnl, cp_fee))

        print("\n--- On-Chain Sample A — BTC 5m Maker Counterparty Decomposition ---")
        for k in sorted(buckets):
            arr = buckets[k]
            sh = sum(x[0] for x in arr)
            usdc = sum(x[1] for x in arr)
            pnl = sum(x[2] for x in arr)
            cpf = sum(x[3] for x in arr)
            rec = {
                "n": len(arr),
                "shares": round(sh, 1),
                "usdc": round(usdc, 2),
                "pnl": round(pnl, 2),
                "roi_pct": round(pnl / max(1e-9, usdc) * 100.0, 2),
                "edge_c": round(pnl / max(1e-9, sh) * 100.0, 2),
                "cp_fee_bps": round(cpf / max(1e-9, usdc) * 10_000.0, 1),
            }
            out["onchain_sample_a_5m"][k] = rec
            print(
                f"  {k:34s}: n={rec['n']:3d} | USDC=${rec['usdc']:7.1f} | "
                f"PnL=${rec['pnl']:+7.2f} ({rec['roi_pct']:+6.2f}%) | "
                f"Edge={rec['edge_c']:+6.2f}c | CP_Fee={rec['cp_fee_bps']:5.1f}bp"
            )
    return out


def run_l2_queue_and_upgrade_audit(
    pure_profiles: dict[str, PurePolyParams],
    w219: list[UnifiedWindow],
    s219: dict[int, tuple[float, float, int]],
    w201_l2: list[UnifiedWindow],
    s201: dict[int, tuple[float, float, int]],
    w74: list[UnifiedWindow],
    s74: dict[int, tuple[float, float, int]],
) -> dict[str, Any]:
    print("\n" + "=" * 88)
    print("SECTION 4: SIMULATOR-VS-LIVE L2 MINT-MATCH QUEUE GAP & MINIMALIST UPGRADES")
    print("=" * 88)
    out: dict[str, Any] = {"l2_queue_nov29_30": {}, "presubmit_upgrades": {}}

    for pname in ("PurePoly_Sticky_70_92_1clip", "PurePoly_Canary_85_96_1clip"):
        pp = pure_profiles[pname]
        out["l2_queue_nov29_30"][pname] = {}
        print(f"\n[{pname}] Real L2 Nov 29-30 (201w) Queue-Position & Rebate Sensitivity:")
        for qf, qlbl, reb in (
            (None, "Strict_ASK_CROSS_0pct_MintMatch", 0.0),
            (1.0, "L2_Queue_100pct_Back", 0.0),
            (0.5, "L2_Queue_50pct_Mid", 0.0),
            (0.15, "L2_Queue_15pct_Front", 0.0),
            (0.15, "L2_Queue_15pct_Front_Plus5.6bpReb", 5.6),
        ):
            out["l2_queue_nov29_30"][pname][qlbl] = {}
            parts: list[str] = []
            for lms in LATENCIES_MS:
                ms, ex = run_unified_replay(
                    w201_l2,
                    s201,
                    "pure",
                    pure_params=pp,
                    lat_ms=lms,
                    use_prints_fill=False,
                    queue_frac=qf,
                    rebate_bps=reb,
                )
                sm = summarize("", ms)
                out["l2_queue_nov29_30"][pname][qlbl][str(lms)] = {
                    "roi_pct": round(sm.roi_pct, 2),
                    "pnl": round(sm.total_pnl, 2),
                    "queue_fills": ex["queue_fills"],
                    "sweep_fills": ex["sweep_fills"],
                }
                parts.append(
                    f"{lms}ms:{sm.roi_pct:+5.2f}%(Q={ex['queue_fills']}/S={ex['sweep_fills']})"
                )
            print(f"  {qlbl:34s} | " + " | ".join(parts))

    # Load 15m book maps for cross-horizon alignment ablation
    m15_nov: dict[int, float] = {}
    for dsn in (DEFAULT_NOV29_DSN, DEFAULT_NOV30_DSN):
        if dsn is None:
            continue
        con = pg_connect(resolve_dsn(dsn))
        for ts_f, yb, ya in con.execute(
            "SELECT ts, yes_bid, yes_ask FROM decision_tape WHERE symbol='BTC' AND horizon_min=15"
        ):
            if yb is not None and ya is not None:
                m15_nov[int(ts_f)] = 0.5 * (float(yb) + float(ya))
        con.close()
    m15_dec7: dict[int, float] = {}
    if DEFAULT_DEC7_DSN:
        con = pg_connect(resolve_dsn(DEFAULT_DEC7_DSN))
        for ts_ms, ub, ua in con.execute(
            "SELECT ts_ms, up_bid, up_ask FROM market_tape "
            "WHERE symbol='BTC' AND interval_mins=15"
        ):
            if ub is not None and ua is not None:
                m15_dec7[int(ts_ms // 1000)] = 0.5 * (float(ub) + float(ua))
        con.close()

    print("\n--- Pre-Submit Book-Native Upgrade Ablation (Sticky FIFO Preserved) ---")
    for pname in ("PurePoly_Sticky_70_92_1clip", "PurePoly_Canary_85_96_1clip"):
        pp = pure_profiles[pname]
        out["presubmit_upgrades"][pname] = {}
        print(f"\n[{pname}] ROI across (120 / 600 / 1500 / 3000 / 5000ms):")
        for ulbl, kw in (
            ("0_Baseline", {}),
            ("1_PreSub_Drop3s>=2c", {"max_drop_3s": 0.02}),
            ("2_PreSub_BookBurst>=1.5x", {"max_book_burst": 1.5}),
            ("3_15m_BookAlign>=0.50", {"use_15m": True}),
            ("4_MakerRebate_+5.6bp", {"rebate_bps": 5.6}),
        ):
            out["presubmit_upgrades"][pname][ulbl] = {}
            parts = []
            for dkey, wins, smap, up, m15, msh in (
                ("219w", w219, s219, True, None, 0),
                ("201w", w201_l2, s201, False, m15_nov, 2),
                ("74w", w74, s74, False, m15_dec7, 0),
            ):
                ckw = {k: v for k, v in kw.items() if k != "use_15m"}
                if kw.get("use_15m"):
                    ckw["m15_map"] = m15
                    ckw["m15_shift"] = msh
                rois: list[str] = []
                out["presubmit_upgrades"][pname][ulbl][dkey] = {}
                for lms in LATENCIES_MS:
                    ms, _ = run_unified_replay(
                        wins, smap, "pure", pure_params=pp, lat_ms=lms, use_prints_fill=up, **ckw
                    )
                    sm = summarize("", ms)
                    out["presubmit_upgrades"][pname][ulbl][dkey][str(lms)] = round(sm.roi_pct, 2)
                    rois.append(f"{sm.roi_pct:+5.2f}%")
                parts.append(f"{dkey}:[{'/'.join(rois)}]")
            print(f"  {ulbl:26s} | " + " | ".join(parts))

    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BTC 5m Whale First-Principles Decomposition & Zero-Binance vs Binance Ablation"
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    v42 = load_v42_params()
    pure_profiles = build_pure_poly_profiles()

    w219, s219, raw_w5, raw_spot = load_219w_dataset()
    w201_s0, s201 = load_201w_dataset(book_shift_sec=0)
    w201_s2, _ = load_201w_dataset(book_shift_sec=2, include_l2_sizes=True)
    w74, s74 = load_dec7_74w_dataset()

    print(
        f"Loaded BTC 5m datasets: 219w={len(w219)}, 201w(s0)={len(w201_s0)}, "
        f"201w(s2, L2)={len(w201_s2)}, Dec7={len(w74)} (total 494 unique windows)"
    )

    report: dict[str, Any] = {}
    report["section1_artifacts"] = run_simulator_artifact_audit(
        v42, raw_w5, raw_spot, w219, s219, w201_s0, w201_s2, s201, w74
    )
    report["section2_latency_ablation"] = run_latency_sweep_ablation(
        v42, pure_profiles, w219, s219, w201_s2, s201, w74, s74
    )
    report["section3_whale_economics"] = run_whale_economics_audit()
    report["section4_l2_and_upgrades"] = run_l2_queue_and_upgrade_audit(
        pure_profiles, w219, s219, w201_s2, s201, w74, s74
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved structured ablation report to {args.json_out}")


if __name__ == "__main__":
    main()
