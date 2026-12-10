"""Strictly causal Pre-Open (-90s..-65s) Mean-Reversion state machine (V1 + V2).

Supports both:
- ``v1_mr4``: Frozen 4-factor spot-only ``MR_Price4`` for BTC 5m (backward-compatible).
- ``v2_5m``: Horizon-matched 5m Spot+Perp+Cross-Asset PreOpen-V2 (``r_0_1m``,
  multi-horizon returns, ``vwap_60m``, ``pos_60m``, ``s_ofi_15m``, ``p_ofi_15m``,
  ``basis_chg_5m`` [+], ``peer_p_ofi_15m``) with automatic Spot-Only fallback.
- ``v2_15m``: Horizon-matched 15m Spot+Perp+Cross-Asset PreOpen-V2 (omits 1m noise;
  adds ``vwap_240m``, ``pos_240m``, ``peer_vwap_60m``) with automatic Spot-Only fallback.

All standardization stats and ``P05/P95`` cutoffs are strictly Train-frozen
(``2024-11-26 .. 2025-11-30``) from ``scripts/preopen_v2_alpha_lab.py``.

Execution invariants (unchanged across V1 and V2):
- Evaluates strictly BEFORE ``t_rel = -65s`` (prior to the opening 60s Chainlink TWAP
  forming during ``[-60s, 0s]``) so Polymarket MMs have not yet repriced the book.
- Logs ``-90s`` and ``-65s`` pre-open CLOB probes on every window.
- Executes strictly 100% Buy-Only Capped-FAK Taker (``max_ask <= 0.51``), then Pure Hold
  to expiry (``TP_LOCK = OFF``, ``SL = OFF``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from poly_mm import state_machine as _sm

_WP, _OI = _sm.WindowPhase, _sm.OrderIntent
_TICK = 0.01
_DESYNC_THR = 0.02
_TAKER_INFLIGHT_NS = 1_500_000_000
_PERP_MAX_LAG_MS = 180_000

# Train-frozen (2024-11-26..2025-11-30, n=106,347) standardization stats for V1 MR_Price4
_MR_PRICE4_STATS: dict[str, tuple[float, float]] = {
    "r_0_5m": (-0.0002, 1.0230),
    "r_5_15m": (0.0015, 0.9907),
    "r_15_60m": (0.0160, 0.9114),
    "r_60_240m": (0.0506, 1.0140),
}
_MR_PRICE4_WEIGHTS: dict[str, float] = {
    "r_0_5m": 0.30,
    "r_5_15m": 0.30,
    "r_15_60m": 0.30,
    "r_60_240m": 0.10,
}

# Exact Train-frozen (2024-11-26..2025-11-30) V2 weights from scripts/preopen_v2_alpha_lab.py
_V2_5M_WEIGHTS_SPOT: dict[str, float] = {
    "r_0_1m": -0.12,
    "r_0_5m": -0.18,
    "r_5_15m": -0.20,
    "r_15_60m": -0.16,
    "r_60_240m": -0.06,
    "vwap_60m": -0.14,
    "pos_60m": -0.08,
    "s_ofi_15m": -0.06,
}
_V2_5M_WEIGHTS_FULL: dict[str, float] = {
    "r_0_1m": -0.0936,
    "r_0_5m": -0.1404,
    "r_5_15m": -0.156,
    "r_15_60m": -0.1248,
    "r_60_240m": -0.0468,
    "vwap_60m": -0.1092,
    "pos_60m": -0.0624,
    "s_ofi_15m": -0.0468,
    "p_ofi_15m": -0.10,
    "basis_chg_5m": 0.06,
    "peer_p_ofi_15m": -0.06,
}

_V2_15M_WEIGHTS_SPOT: dict[str, float] = {
    "r_0_5m": -0.165,
    "r_5_15m": -0.165,
    "r_15_60m": -0.165,
    "r_60_240m": -0.055,
    "vwap_60m": -0.135,
    "vwap_240m": -0.090,
    "pos_60m": -0.1125,
    "pos_240m": -0.0675,
    "s_ofi_15m": -0.045,
}
_V2_15M_WEIGHTS_FULL: dict[str, float] = {
    "r_0_5m": -0.1254,
    "r_5_15m": -0.1254,
    "r_15_60m": -0.1254,
    "r_60_240m": -0.0418,
    "vwap_60m": -0.1026,
    "vwap_240m": -0.0684,
    "pos_60m": -0.0855,
    "pos_240m": -0.0513,
    "s_ofi_15m": -0.0342,
    "p_ofi_15m": -0.08,
    "basis_chg_5m": 0.06,
    "peer_vwap_60m": -0.05,
    "peer_p_ofi_15m": -0.05,
}

# Exact Train-frozen per-sleeve standardization stats (mu, sd) & P05/P95 cutoffs
_V2_SLEEVE_STATS: dict[tuple[str, str], dict[str, tuple[float, float]]] = {
    ("BTC", "v2_5m"): {
        "r_0_1m": (0.004471, 0.989222),
        "r_0_5m": (-0.000257, 1.02313),
        "r_5_15m": (0.001392, 0.990783),
        "r_15_60m": (0.015797, 0.911256),
        "r_60_240m": (0.050173, 1.014168),
        "vwap_60m": (0.015424, 0.854777),
        "vwap_240m": (0.057274, 0.843442),
        "pos_60m": (0.007198, 0.307361),
        "pos_240m": (0.017196, 0.291379),
        "s_ofi_15m": (-0.039612, 0.235071),
        "p_ofi_15m": (-0.010746, 0.178772),
        "basis_chg_5m": (-0.000095, 0.869399),
        "peer_vwap_60m": (0.020723, 0.779006),
        "peer_p_ofi_15m": (-0.012955, 0.128092),
    },
    ("ETH", "v2_5m"): {
        "r_0_1m": (0.00512, 0.99369),
        "r_0_5m": (-0.000029, 1.001927),
        "r_5_15m": (0.002214, 0.968469),
        "r_15_60m": (0.022352, 0.8857),
        "r_60_240m": (0.050658, 1.027439),
        "vwap_60m": (0.027037, 0.806238),
        "vwap_240m": (0.067928, 0.809806),
        "pos_60m": (0.01501, 0.286057),
        "pos_240m": (0.022599, 0.275909),
        "s_ofi_15m": (-0.010468, 0.196949),
        "p_ofi_15m": (-0.010599, 0.151401),
        "basis_chg_5m": (-0.00009, 1.126235),
        "peer_vwap_60m": (0.014917, 0.791279),
        "peer_p_ofi_15m": (-0.013029, 0.138802),
    },
    ("BTC", "v2_15m"): {
        "r_0_1m": (-0.004448, 0.916661),
        "r_0_5m": (0.002011, 0.980965),
        "r_5_15m": (0.000242, 1.011779),
        "r_15_60m": (0.015807, 0.914036),
        "r_60_240m": (0.050421, 1.015899),
        "vwap_60m": (0.017591, 0.854334),
        "vwap_240m": (0.058244, 0.842316),
        "pos_60m": (0.008029, 0.307399),
        "pos_240m": (0.017648, 0.291054),
        "s_ofi_15m": (-0.039702, 0.235904),
        "p_ofi_15m": (-0.010663, 0.179269),
        "basis_chg_5m": (0.010532, 0.81144),
        "peer_vwap_60m": (0.024617, 0.773748),
        "peer_p_ofi_15m": (-0.012744, 0.128114),
    },
    ("ETH", "v2_15m"): {
        "r_0_1m": (-0.003607, 0.903479),
        "r_0_5m": (0.004872, 0.947377),
        "r_5_15m": (-0.00048, 0.995564),
        "r_15_60m": (0.02268, 0.884339),
        "r_60_240m": (0.050451, 1.027223),
        "vwap_60m": (0.030136, 0.79971),
        "vwap_240m": (0.06928, 0.806989),
        "pos_60m": (0.016177, 0.284721),
        "pos_240m": (0.023109, 0.274723),
        "s_ofi_15m": (-0.010414, 0.197054),
        "p_ofi_15m": (-0.010368, 0.15134),
        "basis_chg_5m": (0.013993, 1.067047),
        "peer_vwap_60m": (0.018345, 0.789356),
        "peer_p_ofi_15m": (-0.012892, 0.139243),
    },
}

_V2_FROZEN_CUTOFFS: dict[tuple[str, str, str], tuple[float, float]] = {
    ("BTC", "v2_5m", "full"): (-0.9029, 0.9114),
    ("BTC", "v2_5m", "spot"): (-0.9435, 0.9562),
    ("ETH", "v2_5m", "full"): (-0.8854, 0.9220),
    ("ETH", "v2_5m", "spot"): (-0.9255, 0.9689),
    ("BTC", "v2_15m", "full"): (-0.9967, 1.0033),
    ("BTC", "v2_15m", "spot"): (-1.0536, 1.0725),
    ("ETH", "v2_15m", "full"): (-0.9801, 1.0146),
    ("ETH", "v2_15m", "spot"): (-1.0406, 1.0728),
}


@dataclass(frozen=True, slots=True)
class PreOpenScoreResult:
    """Structured strictly causal pre-open signal evaluation output."""

    score: float
    rv60_bps: float
    lo_cutoff: float
    hi_cutoff: float
    mode: Literal["v1_mr4", "full", "spot", "v3_ma"]
    r_0_1m_raw: float = 0.0
    ret_1m_atr: float | None = None
    fast_ma_mag: float | None = None
    struct_ma_mag: float | None = None
    vwap_60m: float | None = None
    pos_60m: float | None = None
    p_ofi_15m: float | None = None
    basis_chg_5m: float | None = None
    peer_p_ofi_15m: float | None = None


class PreOpenMr5mParams(BaseModel):
    """Parameters for Pre-TWAP (-90s..-65s) Mean-Reversion (V1 & V2, 5m & 15m)."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(default="BTC")
    interval_mins: int = Field(default=5, gt=0)
    signal_version: Literal[
        "v1_mr4", "v2_5m", "v2_15m", "v3_ma_5m", "v3_ma_15m"
    ] = "v1_mr4"
    peer_symbols: tuple[str, ...] = ("BTC", "ETH", "SOL")
    use_perp_and_peers: bool = True
    use_frozen_cutoffs: bool = True
    climax_1m_gate: bool = False
    climax_1m_atr_min: float = Field(default=0.15, ge=0.0, le=5.0)
    maker_first_enabled: bool = False
    maker_start_t_rel: float = Field(default=-88.0, lt=0.0)
    maker_cancel_t_rel: float = Field(default=-63.0, lt=0.0)
    maker_max_bid: float = Field(default=0.50, ge=0.01, le=0.99)
    taker_fallback_enabled: bool = True
    taker_fallback_min_score: float = Field(default=1.30, ge=0.0)
    taker_fallback_max_ask: float = Field(default=0.51, ge=0.01, le=0.99)
    probe_early_t_rel: float = Field(default=-90.0, lt=0.0)
    entry_start_t_rel: float = Field(default=-70.0, lt=0.0)
    entry_cutoff_t_rel: float = Field(default=-65.0, lt=0.0)
    hi_cutoff: float = Field(default=0.87, gt=0.0)
    lo_cutoff: float = Field(default=-0.87, lt=0.0)
    max_ask: float = Field(default=0.51, ge=0.01, le=0.99)
    min_ask: float = Field(default=0.45, ge=0.01, le=0.99)
    max_book_spread: float = Field(default=0.03, gt=0.0, le=1.0)
    reject_complement_desync: bool = True
    order_size: float = Field(default=5.0, gt=0.0)
    max_net_shares: float = Field(default=5.0, gt=0.0)
    taker_slip_cap: float = Field(default=0.0, ge=0.0, le=0.10)
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)
    min_bars_required: int = Field(default=245, ge=65)
    twap_semi_lock_probe_enabled: bool = True


def compute_mr_price4_from_closes(closes: list[float]) -> tuple[float, float] | None:
    """Compute strictly causal ``(score_price4, rv60_bps)`` from closed 1m bar closes.

    Returns ``None`` if fewer than 242 closed 1m bars are available.
    Positive score predicts ``Up`` (fading prior selloff); negative predicts ``Down``.
    """
    n = len(closes)
    if n < 242:
        return None
    ref = n - 1
    lr2_sum = 0.0
    for idx in range(ref - 59, ref + 1):
        c0, c1 = closes[idx - 1], closes[idx]
        if c0 <= 0.0 or c1 <= 0.0:
            return None
        lr = math.log(c1 / c0)
        lr2_sum += lr * lr
    rv60 = max(math.sqrt(lr2_sum / 60.0) * 1e4, 0.5)

    c_ref = closes[ref]
    c_5 = closes[ref - 5]
    c_15 = closes[ref - 15]
    c_60 = closes[ref - 60]
    c_240 = closes[ref - 240]
    if min(c_ref, c_5, c_15, c_60, c_240) <= 0.0:
        return None

    raw = {
        "r_0_5m": math.log(c_ref / c_5) * 1e4 / (rv60 * math.sqrt(5.0)),
        "r_5_15m": math.log(c_5 / c_15) * 1e4 / (rv60 * math.sqrt(10.0)),
        "r_15_60m": math.log(c_15 / c_60) * 1e4 / (rv60 * math.sqrt(45.0)),
        "r_60_240m": math.log(c_60 / c_240) * 1e4 / (rv60 * math.sqrt(180.0)),
    }
    weighted_sum = 0.0
    for key, w in _MR_PRICE4_WEIGHTS.items():
        mu, sd = _MR_PRICE4_STATS[key]
        z = max(-5.0, min(5.0, (raw[key] - mu) / sd))
        weighted_sum += w * z
    return (-weighted_sum, rv60)


def _compute_bar_vwap_dev(bars: list[Any], rv60: float, win: int) -> float | None:
    if len(bars) < win:
        return None
    sl = bars[-win:]
    vol_sum = 0.0
    qvol_sum = 0.0
    for b in sl:
        v = max(0.0, float(getattr(b, "volume", 0.0)))
        c = float(b.close)
        if c <= 0.0:
            return None
        qv = float(getattr(b, "quote_volume", 0.0))
        if qv <= 0.0 and v > 0.0:
            qv = v * c
        vol_sum += v
        qvol_sum += qv
    c_ref = float(sl[-1].close)
    vwap = (qvol_sum / vol_sum) if vol_sum > 1e-12 else c_ref
    if vwap <= 0.0:
        return None
    return math.log(c_ref / vwap) * 1e4 / (rv60 * math.sqrt(win / 3.0))


def _compute_bar_pos_rng(bars: list[Any], win: int) -> float | None:
    if len(bars) < win:
        return None
    sl = bars[-win:]
    hh = max(float(b.high) for b in sl)
    ll = min(float(b.low) for b in sl)
    rng = hh - ll
    if rng <= 1e-12:
        return 0.0
    return (float(sl[-1].close) - ll) / rng - 0.5


def _compute_bar_ofi(bars: list[Any], win: int) -> float | None:
    if len(bars) < win:
        return None
    sl = bars[-win:]
    sv = sum(max(0.0, float(getattr(b, "volume", 0.0))) for b in sl)
    if sv <= 1e-12:
        return 0.0
    sb = sum(max(0.0, float(getattr(b, "taker_buy_base", 0.0))) for b in sl)
    return max(-1.0, min(1.0, (2.0 * sb - sv) / sv))


def _compute_perp_ofi(perp_bars: list[tuple[int, float, float, float]], win: int) -> float | None:
    if len(perp_bars) < win:
        return None
    sl = perp_bars[-win:]
    sv = sum(max(0.0, float(row[2])) for row in sl)
    if sv <= 1e-12:
        return 0.0
    sb = sum(max(0.0, float(row[3])) for row in sl)
    return max(-1.0, min(1.0, (2.0 * sb - sv) / sv))


def _compute_rv60_from_bars(bars: list[Any]) -> float | None:
    if len(bars) < 61:
        return None
    lr2_sum = 0.0
    for idx in range(len(bars) - 60, len(bars)):
        c0 = float(bars[idx - 1].close)
        c1 = float(bars[idx].close)
        if c0 <= 0.0 or c1 <= 0.0:
            return None
        lr = math.log(c1 / c0)
        lr2_sum += lr * lr
    return max(math.sqrt(lr2_sum / 60.0) * 1e4, 0.5)


def compute_preopen_v2_score(
    bars: list[Any],
    *,
    symbol: str,
    signal_version: Literal["v2_5m", "v2_15m"],
    perp_bars: list[tuple[int, float, float, float]] | None = None,
    peer_spot_bars: dict[str, list[Any]] | None = None,
    peer_perp_bars: dict[str, list[tuple[int, float, float, float]]] | None = None,
    use_perp_and_peers: bool = True,
) -> PreOpenScoreResult | None:
    """Compute strictly causal PreOpen-V2 score from closed 1m Spot (+ optional Perp/Peer) bars.

    Gracefully falls back to the Train-frozen Spot-Only weights and cutoffs whenever
    Perp or Peer klines are unavailable or stale (>180s behind latest spot bar).
    """
    n = len(bars)
    if n < 242:
        return None
    rv60 = _compute_rv60_from_bars(bars)
    if rv60 is None:
        return None

    c_ref = float(bars[-1].close)
    c_1 = float(bars[-2].close)
    c_5 = float(bars[-6].close)
    c_15 = float(bars[-16].close)
    c_60 = float(bars[-61].close)
    c_240 = float(bars[-241].close)
    if min(c_ref, c_1, c_5, c_15, c_60, c_240) <= 0.0:
        return None

    vwap_60m = _compute_bar_vwap_dev(bars, rv60, 60)
    vwap_240m = _compute_bar_vwap_dev(bars, rv60, 240)
    pos_60m = _compute_bar_pos_rng(bars, 60)
    pos_240m = _compute_bar_pos_rng(bars, 240)
    s_ofi_15m = _compute_bar_ofi(bars, 15)
    if None in (vwap_60m, vwap_240m, pos_60m, pos_240m, s_ofi_15m):
        return None

    r_0_1m_raw = math.log(c_ref / c_1) * 1e4
    raw: dict[str, float] = {
        "r_0_1m": r_0_1m_raw / rv60,
        "r_0_5m": math.log(c_ref / c_5) * 1e4 / (rv60 * math.sqrt(5.0)),
        "r_5_15m": math.log(c_5 / c_15) * 1e4 / (rv60 * math.sqrt(10.0)),
        "r_15_60m": math.log(c_15 / c_60) * 1e4 / (rv60 * math.sqrt(45.0)),
        "r_60_240m": math.log(c_60 / c_240) * 1e4 / (rv60 * math.sqrt(180.0)),
        "vwap_60m": float(vwap_60m),
        "vwap_240m": float(vwap_240m),
        "pos_60m": float(pos_60m),
        "pos_240m": float(pos_240m),
        "s_ofi_15m": float(s_ofi_15m),
    }

    clean_sym = symbol.strip().upper().removesuffix("USDT")
    stat_key = (clean_sym, signal_version)
    if stat_key not in _V2_SLEEVE_STATS:
        stat_key = ("BTC", signal_version)
    stats = _V2_SLEEVE_STATS[stat_key]

    latest_spot_ms = int(getattr(bars[-1], "open_ms", 0))
    p_ofi_15m: float | None = None
    basis_chg_5m: float | None = None
    peer_p_ofi_15m: float | None = None
    peer_vwap_60m: float | None = None

    if use_perp_and_peers and perp_bars and len(perp_bars) >= 15:
        perp_by_ms = {int(r[0]): r for r in perp_bars}
        latest_perp_ms = int(perp_bars[-1][0])
        if latest_spot_ms == 0 or abs(latest_perp_ms - latest_spot_ms) <= _PERP_MAX_LAG_MS:
            p_ofi_15m = _compute_perp_ofi(perp_bars, 15)
            # Align spot & perp timestamps for exact 5m basis change
            spot_by_ms = {
                int(getattr(b, "open_ms", i)): float(b.close) for i, b in enumerate(bars[-30:])
            }
            common_ms = sorted(set(spot_by_ms.keys()) & set(perp_by_ms.keys()))
            if len(common_ms) >= 6:
                k_now = common_ms[-1]
                k_prev = common_ms[-6]
                s_now, p_now = spot_by_ms[k_now], float(perp_by_ms[k_now][1])
                s_prev, p_prev = spot_by_ms[k_prev], float(perp_by_ms[k_prev][1])
                if min(s_now, p_now, s_prev, p_prev) > 0.0:
                    basis_chg_5m = (math.log(p_now / s_now) - math.log(p_prev / s_prev)) * 1e4

    if use_perp_and_peers and peer_perp_bars:
        peer_ofis: list[float] = []
        for psym, pbars in peer_perp_bars.items():
            if psym.upper() == clean_sym or len(pbars) < 15:
                continue
            if latest_spot_ms > 0 and abs(int(pbars[-1][0]) - latest_spot_ms) > _PERP_MAX_LAG_MS:
                continue
            val = _compute_perp_ofi(pbars, 15)
            if val is not None:
                peer_ofis.append(val)
        if peer_ofis:
            peer_p_ofi_15m = sum(peer_ofis) / len(peer_ofis)

    if use_perp_and_peers and signal_version == "v2_15m" and peer_spot_bars:
        peer_vwaps: list[float] = []
        for psym, sbars in peer_spot_bars.items():
            if psym.upper() == clean_sym or len(sbars) < 61:
                continue
            p_open_ms = int(getattr(sbars[-1], "open_ms", 0))
            if (
                latest_spot_ms > 0
                and p_open_ms > 0
                and abs(p_open_ms - latest_spot_ms) > _PERP_MAX_LAG_MS
            ):
                continue
            prv60 = _compute_rv60_from_bars(sbars)
            if prv60 is None:
                continue
            pvw = _compute_bar_vwap_dev(sbars, prv60, 60)
            if pvw is not None:
                peer_vwaps.append(pvw)
        if peer_vwaps:
            peer_vwap_60m = sum(peer_vwaps) / len(peer_vwaps)

    can_use_full = (
        use_perp_and_peers
        and p_ofi_15m is not None
        and basis_chg_5m is not None
        and peer_p_ofi_15m is not None
        and (signal_version == "v2_5m" or peer_vwap_60m is not None)
    )

    if can_use_full:
        raw["p_ofi_15m"] = float(p_ofi_15m)  # type: ignore[arg-type]
        raw["basis_chg_5m"] = float(basis_chg_5m)  # type: ignore[arg-type]
        raw["peer_p_ofi_15m"] = float(peer_p_ofi_15m)  # type: ignore[arg-type]
        if peer_vwap_60m is not None:
            raw["peer_vwap_60m"] = float(peer_vwap_60m)
        weights = _V2_5M_WEIGHTS_FULL if signal_version == "v2_5m" else _V2_15M_WEIGHTS_FULL
        mode: Literal["full", "spot"] = "full"
    else:
        weights = _V2_5M_WEIGHTS_SPOT if signal_version == "v2_5m" else _V2_15M_WEIGHTS_SPOT
        mode = "spot"

    score = 0.0
    for key, w in weights.items():
        mu, sd = stats[key]
        z = max(-5.0, min(5.0, (raw[key] - mu) / sd))
        score += w * z

    cut_key = (stat_key[0], signal_version, mode)
    lo_cut, hi_cut = _V2_FROZEN_CUTOFFS[cut_key]
    return PreOpenScoreResult(
        score=score,
        rv60_bps=rv60,
        lo_cutoff=lo_cut,
        hi_cutoff=hi_cut,
        mode=mode,
        r_0_1m_raw=r_0_1m_raw,
        vwap_60m=raw["vwap_60m"],
        pos_60m=raw["pos_60m"],
        p_ofi_15m=p_ofi_15m,
        basis_chg_5m=basis_chg_5m,
        peer_p_ofi_15m=peer_p_ofi_15m,
    )


def _ema_last(values: list[float], period: int) -> float | None:
    if len(values) < period or period <= 0:
        return None
    alpha = 2.0 / (period + 1.0)
    val = sum(values[:period]) / period
    for x in values[period:]:
        val = alpha * x + (1.0 - alpha) * val
    return val


def _wilder_atr_1m(bars: list[Any], period: int = 14) -> float | None:
    if len(bars) < period + 1:
        return None
    # Use trailing window sufficient for Wilder smoothing convergence
    sl = bars[-max(period * 6, 84) :]
    trs: list[float] = []
    for i, b in enumerate(sl):
        hi = float(b.high)
        lo = float(b.low)
        if i == 0:
            trs.append(max(0.0, hi - lo))
        else:
            pc = float(sl[i - 1].close)
            trs.append(max(hi - lo, abs(hi - pc), abs(lo - pc)))
    if len(trs) < period:
        return None
    atr = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / period
    last_close = float(sl[-1].close)
    if last_close <= 0.0:
        return None
    return max(atr, last_close * 1.5e-4)


def _closed_tf_closes(bars: list[Any], tf_mins: int) -> list[float]:
    """Extract strictly closed higher-timeframe closes from ordered 1m bars."""
    tf_ms = tf_mins * 60_000
    out: list[float] = []
    has_ts = int(getattr(bars[-1], "open_ms", 0)) > 0
    if has_ts:
        for b in bars:
            oms = int(getattr(b, "open_ms", 0))
            if oms <= 0:
                continue
            bucket = (oms // tf_ms) * tf_ms
            if oms + 60_000 == bucket + tf_ms:
                c = float(b.close)
                if c > 0.0:
                    out.append(c)
        return out
    # Fallback for synthetic bars without open_ms
    for idx in range(tf_mins - 1, len(bars), tf_mins):
        c = float(bars[idx].close)
        if c > 0.0:
            out.append(c)
    return out


def compute_preopen_v3_ma_score(
    bars: list[Any],
    *,
    lo_cutoff: float = -1.15,
    hi_cutoff: float = 1.15,
) -> PreOpenScoreResult | None:
    """Compute strictly causal PreOpen-MA-V3 Multi-TF MA Gravity score.

    Validated on 60d BTCUSDT & ETHUSDT 1m klines (40d Train / 20d Strict OOS,
    strictly before T-65s opening TWAP, 12/12 +/-20% perturbations positive):
    - Fast MA Magnet (35%): 1m EMA20, 1m EMA50, 5m EMA7 distance in ATR_1m
    - Structural MA Gravity (30%): 5m EMA20/50, 15m EMA20/50, 60m EMA20/50
    - Short-term 5m Stretch (20%): -ret_5m / (2.5 * ATR_1m)
    - 60m VWAP Gravity (15%): (vwap_60m - spot) / (3.0 * ATR_1m)

    Positive score predicts ``Up`` (price pulled upward toward MAs); negative predicts ``Down``.
    """
    if len(bars) < 65:
        return None
    closes_1m = [float(b.close) for b in bars if float(b.close) > 0.0]
    if len(closes_1m) < 65:
        return None
    spot = closes_1m[-1]
    prev_1m = closes_1m[-2]
    prev_5m = closes_1m[-6]
    atr = _wilder_atr_1m(bars, 14)
    rv60 = _compute_rv60_from_bars(bars)
    if atr is None or atr <= 0.0 or rv60 is None:
        return None

    c5 = _closed_tf_closes(bars, 5)
    c15 = _closed_tf_closes(bars, 15)
    c60 = _closed_tf_closes(bars, 60)

    fast_vals = [
        _ema_last(closes_1m, 20),
        _ema_last(closes_1m, 50),
        _ema_last(c5, 7),
    ]
    fast_diffs = [
        max(-6.0, min(6.0, (mv - spot) / atr)) for mv in fast_vals if mv is not None and mv > 0.0
    ]
    if not fast_diffs:
        return None
    fast_mag = max(-3.0, min(3.0, (sum(fast_diffs) / len(fast_diffs)) / 2.5))

    struct_vals = [
        _ema_last(c5, 20),
        _ema_last(c5, 50),
        _ema_last(c15, 20),
        _ema_last(c15, 50),
        _ema_last(c60, 20),
        _ema_last(c60, 50),
    ]
    struct_diffs = [
        max(-8.0, min(8.0, (mv - spot) / atr))
        for mv in struct_vals
        if mv is not None and mv > 0.0
    ]
    struct_mag = (
        max(-3.0, min(3.0, (sum(struct_diffs) / len(struct_diffs)) / 3.0))
        if struct_diffs
        else fast_mag
    )

    ret_1m_atr = (spot - prev_1m) / atr
    ret_5m_atr = (spot - prev_5m) / atr
    r_0_1m_raw = math.log(spot / prev_1m) * 1e4

    # 60m VWAP gravity in ATR units (falls back smoothly to 60m close mean if volume=0)
    sl60 = bars[-60:]
    vol_sum = 0.0
    qvol_sum = 0.0
    for b in sl60:
        v = max(0.0, float(getattr(b, "volume", 0.0)))
        c = float(b.close)
        qv = float(getattr(b, "quote_volume", 0.0))
        if qv <= 0.0 and v > 0.0:
            qv = v * c
        vol_sum += v
        qvol_sum += qv
    vwap60 = (qvol_sum / vol_sum) if vol_sum > 1e-12 else (sum(closes_1m[-60:]) / 60.0)
    vwap_grav = max(-3.0, min(3.0, ((vwap60 - spot) / atr) / 3.0))

    score = (
        0.35 * fast_mag
        + 0.30 * struct_mag
        + 0.20 * max(-3.0, min(3.0, -ret_5m_atr / 2.5))
        + 0.15 * vwap_grav
    )
    return PreOpenScoreResult(
        score=score,
        rv60_bps=rv60,
        lo_cutoff=lo_cutoff,
        hi_cutoff=hi_cutoff,
        mode="v3_ma",
        r_0_1m_raw=r_0_1m_raw,
        ret_1m_atr=ret_1m_atr,
        fast_ma_mag=fast_mag,
        struct_ma_mag=struct_mag,
        vwap_60m=vwap_grav,
    )


class PreOpenMr5mStateMachine:
    """Strictly causal Pre-Open (-90s..-65s) Mean-Reversion state machine (V1 & V2)."""

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: PreOpenMr5mParams,
        *,
        tracker: Any | None = None,
        intel_hub: Any | None = None,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = window_start_ns
        self.window_end_ns = window_end_ns
        self.params = params
        self._tracker = tracker
        self._intel_hub = intel_hub

        self.effective_order_size = params.order_size
        self.effective_max_net_shares = params.max_net_shares
        self.spot_open: float | None = None
        self.sizing_decision: Any = None
        self.active_order: _sm.ActiveOrder | None = None
        self.last_mid_up: float | None = None
        self.last_best_bid_peg: float | None = None
        self.last_p_twap_bs_up: float | None = None
        self.sizing_frozen: bool = False
        self.phase: _sm.WindowPhase = _WP.IDLE

        self.up_shares: float = 0.0
        self.dn_shares: float = 0.0
        self.up_cost: float = 0.0
        self.dn_cost: float = 0.0
        self.merged_shares: float = 0.0
        self.pending_merge_shares: float = 0.0
        self.total_fees: float = 0.0
        self.flips: int = 0
        self.tp_cycles: int = 0
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.merge_requests: int = 0
        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}

        self._now: int = 0
        self._pending_taker_id: str | None = None
        self._pending_taker_ns: int = 0
        self._pending_cancel_id: str | None = None
        self._entry_attempted: bool = False
        self._maker_attempted: bool = False
        self._taker_attempted: bool = False
        self._score_cache_key: tuple[int, int] | None = None
        self._score_cache_val: PreOpenScoreResult | None = None
        self._probe_90_done: bool = False
        self._probe_65_done: bool = False
        self.pending_probes: list[dict[str, Any]] = []
        self.last_score_price4: float | None = None
        self.last_rv60_bps: float | None = None
        self.last_score_result: PreOpenScoreResult | None = None
        self._twap_probe: Any | None = None
        if params.twap_semi_lock_probe_enabled:
            from poly_mm.twap_preopen_probe import PreOpenTwapSemiLockAnalyzer

            self._twap_probe = PreOpenTwapSemiLockAnalyzer(
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
            )

    @property
    def duration_sec(self) -> float:
        return max(0.0, (self.window_end_ns - self.window_start_ns) / 1e9)

    @property
    def effective_clip_shares(self) -> float:
        return self.effective_order_size

    @property
    def net_shares(self) -> float:
        return self.up_shares - self.dn_shares

    @property
    def abs_net(self) -> float:
        return abs(self.up_shares - self.dn_shares)

    @property
    def matched_shares(self) -> float:
        return min(self.up_shares, self.dn_shares)

    @property
    def dominant_side(self) -> _sm.Outcome | None:
        if self.up_shares > self.dn_shares + 1e-6:
            return "Up"
        if self.dn_shares > self.up_shares + 1e-6:
            return "Down"
        return None

    @property
    def dominant_vwap(self) -> float | None:
        side = self.dominant_side
        if side == "Up" and self.up_shares > 1e-9:
            return self.up_cost / self.up_shares
        if side == "Down" and self.dn_shares > 1e-9:
            return self.dn_cost / self.dn_shares
        return None

    def open_inventory_value_usdc(self) -> float:
        matched = self.matched_shares
        net_up = max(0.0, self.up_shares - matched)
        net_dn = max(0.0, self.dn_shares - matched)
        mid_up = self.last_mid_up if self.last_mid_up is not None else 0.5
        mid_up = max(0.01, min(0.99, mid_up))
        return matched + net_up * mid_up + net_dn * (1.0 - mid_up)

    def set_spot_open(self, spot_open: float, *, clean: bool = True) -> None:
        _ = clean
        if spot_open > 0.0:
            self.spot_open = float(spot_open)

    def _record_blocked(self, reason: str) -> None:
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1

    def _compute_score(self, ts_ns: int) -> PreOpenScoreResult | None:
        p = self.params
        trk_ver = int(getattr(self._tracker, "_version", 0)) if self._tracker is not None else 0
        cache_key = (trk_ver, int(ts_ns // 60_000_000_000))
        if (
            p.signal_version in ("v3_ma_5m", "v3_ma_15m")
            and self._score_cache_key == cache_key
            and self._score_cache_val is not None
        ):
            return self._score_cache_val

        bars: list[Any] = []
        if self._tracker is not None and hasattr(self._tracker, "_causal_bars"):
            bars = list(self._tracker._causal_bars(ts_ns))
        if len(bars) < p.min_bars_required and self._intel_hub is not None and hasattr(
            self._intel_hub, "causal_spot_bars"
        ):
            hub_bars = list(self._intel_hub.causal_spot_bars(p.symbol, ts_ns))
            if len(hub_bars) > len(bars):
                bars = hub_bars
        if len(bars) < p.min_bars_required:
            return None

        if p.signal_version in ("v3_ma_5m", "v3_ma_15m"):
            v3_res = compute_preopen_v3_ma_score(
                bars,
                lo_cutoff=p.lo_cutoff,
                hi_cutoff=p.hi_cutoff,
            )
            if v3_res is None:
                return None
            self.last_score_price4 = v3_res.score
            self.last_rv60_bps = v3_res.rv60_bps
            self.last_score_result = v3_res
            self._score_cache_key = cache_key
            self._score_cache_val = v3_res
            return v3_res

        if p.signal_version == "v1_mr4":
            closes = [float(b.close) for b in bars[-260:]]
            res = compute_mr_price4_from_closes(closes)
            if res is None:
                return None
            score, rv60 = res
            out = PreOpenScoreResult(
                score=score,
                rv60_bps=rv60,
                lo_cutoff=p.lo_cutoff,
                hi_cutoff=p.hi_cutoff,
                mode="v1_mr4",
            )
            self.last_score_price4 = score
            self.last_rv60_bps = rv60
            self.last_score_result = out
            return out

        perp_bars = None
        peer_spot: dict[str, list[Any]] | None = None
        peer_perp: dict[str, list[tuple[int, float, float, float]]] | None = None
        if p.use_perp_and_peers and self._intel_hub is not None:
            if hasattr(self._intel_hub, "causal_perp_bars"):
                perp_bars = self._intel_hub.causal_perp_bars(p.symbol, ts_ns)
                peer_perp = {
                    psym: self._intel_hub.causal_perp_bars(psym, ts_ns)
                    for psym in p.peer_symbols
                }
            if hasattr(self._intel_hub, "causal_spot_bars"):
                peer_spot = {
                    psym: self._intel_hub.causal_spot_bars(psym, ts_ns)
                    for psym in p.peer_symbols
                }

        v2_res = compute_preopen_v2_score(
            bars[-260:],
            symbol=p.symbol,
            signal_version=p.signal_version,
            perp_bars=perp_bars,
            peer_spot_bars=peer_spot,
            peer_perp_bars=peer_perp,
            use_perp_and_peers=p.use_perp_and_peers,
        )
        if v2_res is None:
            return None
        if not p.use_frozen_cutoffs:
            v2_res = PreOpenScoreResult(
                score=v2_res.score,
                rv60_bps=v2_res.rv60_bps,
                lo_cutoff=p.lo_cutoff,
                hi_cutoff=p.hi_cutoff,
                mode=v2_res.mode,
                r_0_1m_raw=v2_res.r_0_1m_raw,
                vwap_60m=v2_res.vwap_60m,
                pos_60m=v2_res.pos_60m,
                p_ofi_15m=v2_res.p_ofi_15m,
                basis_chg_5m=v2_res.basis_chg_5m,
                peer_p_ofi_15m=v2_res.peer_p_ofi_15m,
            )
        self.last_score_price4 = v2_res.score
        self.last_rv60_bps = v2_res.rv60_bps
        self.last_score_result = v2_res
        return v2_res

    def _resolve_target_side(self, res: PreOpenScoreResult | None) -> _sm.Outcome | None:
        if res is None:
            return None
        if res.score >= res.hi_cutoff:
            return "Up"
        if res.score <= res.lo_cutoff:
            return "Down"
        return None

    def _emit_probe(
        self,
        tag: str,
        t_rel: float,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
        res: PreOpenScoreResult | None,
    ) -> None:
        p = self.params
        score = res.score if res is not None else None
        rv60 = res.rv60_bps if res is not None else None
        target_side = self._resolve_target_side(res)
        target_ask = (
            book_up.ask
            if target_side == "Up"
            else (book_dn.ask if target_side == "Down" else None)
        )
        payload: dict[str, Any] = {
            "tag": tag,
            "symbol": p.symbol,
            "interval_mins": p.interval_mins,
            "signal_version": p.signal_version,
            "signal_mode": res.mode if res is not None else None,
            "condition_id": self.condition_id,
            "window_start_sec": self.window_start_ns // 1_000_000_000,
            "t_rel": round(t_rel, 1),
            "score_price4": round(score, 4) if score is not None else None,
            "rv60_bps": round(rv60, 2) if rv60 is not None else None,
            "target_side": target_side,
            "target_ask": round(target_ask, 4) if target_ask is not None else None,
            "ask_le_51": bool(target_ask is not None and target_ask <= p.max_ask + 1e-9),
            "up_bid": round(book_up.bid, 4),
            "up_ask": round(book_up.ask, 4),
            "up_ask_sz": round(book_up.ask_size, 1),
            "dn_bid": round(book_dn.bid, 4),
            "dn_ask": round(book_dn.ask, 4),
            "dn_ask_sz": round(book_dn.ask_size, 1),
        }
        if res is not None and p.signal_version != "v1_mr4":
            payload.update(
                {
                    "lo_cut": round(res.lo_cutoff, 4),
                    "hi_cut": round(res.hi_cutoff, 4),
                    "vwap_60m": round(res.vwap_60m, 3) if res.vwap_60m is not None else None,
                    "pos_60m": round(res.pos_60m, 3) if res.pos_60m is not None else None,
                    "p_ofi_15m": round(res.p_ofi_15m, 3) if res.p_ofi_15m is not None else None,
                    "basis_chg_5m": (
                        round(res.basis_chg_5m, 3) if res.basis_chg_5m is not None else None
                    ),
                    "peer_p_ofi_15m": (
                        round(res.peer_p_ofi_15m, 3) if res.peer_p_ofi_15m is not None else None
                    ),
                }
            )
        self.pending_probes.append(payload)

    def _absorb_twap_probes(self) -> None:
        if self._twap_probe is None:
            return
        emitted = self._twap_probe.drain_probes()
        if emitted:
            self.pending_probes.extend(emitted)

    def drain_probes(self) -> list[dict[str, Any]]:
        self._absorb_twap_probes()
        out = list(self.pending_probes)
        self.pending_probes.clear()
        return out

    def check_merge(self, ts_ns: int) -> _sm.RequestMerge | None:
        _ = ts_ns
        return None

    def on_book_update(
        self, ts_ns: int, book_up: _sm.BookTop, book_dn: _sm.BookTop
    ) -> list[_sm.Action]:
        self._now = ts_ns = max(ts_ns, self._now)
        if self._twap_probe is not None:
            self._twap_probe.on_book_update(ts_ns, book_up, book_dn)
            self._absorb_twap_probes()
        p = self.params
        tau = (self.window_end_ns - ts_ns) / 1e9
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        if book_up.bid > 0.0 and book_up.ask > 0.0:
            self.last_mid_up = 0.5 * (book_up.bid + book_up.ask)
        if tau <= 0.0:
            self.phase = _WP.EXPIRED
            if (
                self.active_order is not None
                and self._pending_cancel_id != self.active_order.client_order_id
            ):
                cid = self.active_order.client_order_id
                self._pending_cancel_id = cid
                self.cancels_by_reason["window_expired"] = (
                    self.cancels_by_reason.get("window_expired", 0) + 1
                )
                return [_sm.CancelOrder(cid, reason="window_expired")]
            return []

        # 1. Record empirical -90s and -65s pre-open CLOB probes on every window
        if not self._probe_90_done and p.probe_early_t_rel <= t_rel < p.entry_cutoff_t_rel + 2.0:
            self._probe_90_done = True
            self._emit_probe("probe_90s", t_rel, book_up, book_dn, self._compute_score(ts_ns))

        # 1b. Maker-First Pre-Open Execution Path (0% Maker fee, cancelled before -60s TWAP!)
        if p.maker_first_enabled:
            if self.active_order is not None:
                if t_rel >= p.maker_cancel_t_rel - 1e-9:
                    cid = self.active_order.client_order_id
                    if self._pending_cancel_id != cid:
                        self._pending_cancel_id = cid
                        self.cancels_by_reason["preopen_maker_timeout"] = (
                            self.cancels_by_reason.get("preopen_maker_timeout", 0) + 1
                        )
                        return [_sm.CancelOrder(cid, reason="preopen_maker_timeout")]
                return []

            if t_rel < p.maker_start_t_rel - 1e-9:
                self._record_blocked("preopen_too_early")
                return []

            if (
                not self._probe_65_done
                and p.entry_start_t_rel - 1e-9 <= t_rel <= p.entry_cutoff_t_rel + 5.0
            ):
                self._probe_65_done = True
                self._emit_probe("probe_65s", t_rel, book_up, book_dn, self._compute_score(ts_ns))

            if t_rel > -60.5:
                self._record_blocked("post_preopen_cutoff")
                return []

            if self.abs_net >= 1.0:
                self._record_blocked("max_inventory")
                return []

            if (
                self._pending_taker_id is not None
                and ts_ns - self._pending_taker_ns < _TAKER_INFLIGHT_NS
            ):
                return []

            score_res = self._compute_score(ts_ns)
            if score_res is None:
                self._record_blocked("mr_warmup")
                return []
            side = self._resolve_target_side(score_res)
            if side is None:
                self._record_blocked("mr_below_threshold")
                return []

            if p.climax_1m_gate:
                dir_sign = 1.0 if side == "Up" else -1.0
                if score_res.ret_1m_atr is not None:
                    if dir_sign * score_res.ret_1m_atr > -p.climax_1m_atr_min + 1e-9:
                        self._record_blocked("preopen_no_1m_climax")
                        return []
                elif dir_sign * score_res.r_0_1m_raw >= 0.0:
                    self._record_blocked("preopen_no_1m_climax")
                    return []

            if (
                p.reject_complement_desync
                and book_up.bid > 0.0
                and book_dn.ask > 0.0
                and abs(book_up.bid + book_dn.ask - 1.0) >= _DESYNC_THR
            ):
                self._record_blocked("complement_desync")
                return []

            sb = book_up if side == "Up" else book_dn
            if sb.ask <= 0.0 or sb.ask - sb.bid > p.max_book_spread + 1e-9:
                self._record_blocked("preopen_wide_spread")
                return []

            # Phase A: Maker Post-Only Bid during [maker_start_t_rel, maker_cancel_t_rel)
            if t_rel < p.maker_cancel_t_rel - 1e-9:
                if self._maker_attempted:
                    return []
                if sb.ask > p.max_ask + 1e-9 or sb.ask < p.min_ask - 1e-9:
                    self._record_blocked("preopen_ask_out_of_band")
                    return []
                bid_px = min(p.maker_max_bid, round(sb.ask - _TICK, 4))
                if bid_px < max(0.05, p.min_ask - 0.05) - 1e-9:
                    self._record_blocked("preopen_bid_out_of_band")
                    return []
                self._maker_attempted = True
                self._entry_attempted = True
                self.phase = _WP.BUILDING
                return [_sm.PlaceMakerBid(side, bid_px, self.effective_order_size, _OI.BUILD)]

            # Phase B: High-conviction Taker FAK fallback during [maker_cancel_t_rel, -60.5s]
            if (
                p.taker_fallback_enabled
                and not self._taker_attempted
                and abs(score_res.score) >= p.taker_fallback_min_score - 1e-9
            ):
                if sb.ask > p.taker_fallback_max_ask + 1e-9 or sb.ask < p.min_ask - 1e-9:
                    self._record_blocked("preopen_fallback_ask_high")
                    return []
                self._taker_attempted = True
                self._entry_attempted = True
                self.phase = _WP.BUILDING
                return [_sm.PlaceTakerBuy(side, self.effective_order_size, sb.ask, _OI.BUILD)]

            return []

        if t_rel < p.entry_start_t_rel - 1e-9:
            self._record_blocked("preopen_too_early")
            return []

        if (
            not self._probe_65_done
            and p.entry_start_t_rel - 1e-9 <= t_rel <= p.entry_cutoff_t_rel + 5.0
        ):
            self._probe_65_done = True
            self._emit_probe("probe_65s", t_rel, book_up, book_dn, self._compute_score(ts_ns))

        # 2. Hard cutoff at t_rel > -65s (5s before opening 60s Chainlink TWAP begins)
        if t_rel > p.entry_cutoff_t_rel + 1e-9:
            self._record_blocked("post_preopen_cutoff")
            return []

        if self._entry_attempted or self.abs_net >= 1.0:
            self._record_blocked("max_inventory")
            return []

        if (
            self._pending_taker_id is not None
            and ts_ns - self._pending_taker_ns < _TAKER_INFLIGHT_NS
        ):
            return []

        score_res = self._compute_score(ts_ns)
        if score_res is None:
            self._record_blocked("mr_warmup")
            return []
        side = self._resolve_target_side(score_res)
        if side is None:
            self._record_blocked("mr_below_threshold")
            return []

        if p.climax_1m_gate:
            dir_sign = 1.0 if side == "Up" else -1.0
            if score_res.ret_1m_atr is not None:
                if dir_sign * score_res.ret_1m_atr > -p.climax_1m_atr_min + 1e-9:
                    self._record_blocked("preopen_no_1m_climax")
                    return []
            elif dir_sign * score_res.r_0_1m_raw >= 0.0:
                self._record_blocked("preopen_no_1m_climax")
                return []

        if (
            p.reject_complement_desync
            and book_up.bid > 0.0
            and book_dn.ask > 0.0
            and abs(book_up.bid + book_dn.ask - 1.0) >= _DESYNC_THR
        ):
            self._record_blocked("complement_desync")
            return []

        sb = book_up if side == "Up" else book_dn
        if sb.ask <= 0.0 or sb.ask - sb.bid > p.max_book_spread + 1e-9:
            self._record_blocked("preopen_wide_spread")
            return []
        if sb.ask > p.max_ask + 1e-9 or sb.ask < p.min_ask - 1e-9:
            self._record_blocked("preopen_ask_out_of_band")
            return []

        self._entry_attempted = True
        self.phase = _WP.BUILDING
        cap_px = min(
            p.max_ask,
            round(math.ceil((sb.ask + p.taker_slip_cap) / _TICK - 1e-9) * _TICK, 4),
        )
        return [_sm.PlaceTakerBuy(side, self.effective_order_size, cap_px, _OI.BUILD)]

    def on_timer(self, ts_ns: int) -> list[_sm.Action]:
        self._now = max(ts_ns, self._now)
        p = self.params
        if p.maker_first_enabled and self.active_order is not None:
            t_rel = (self._now - self.window_start_ns) / 1e9
            if t_rel >= p.maker_cancel_t_rel - 1e-9:
                cid = self.active_order.client_order_id
                if self._pending_cancel_id != cid:
                    self._pending_cancel_id = cid
                    self.cancels_by_reason["preopen_maker_timeout"] = (
                        self.cancels_by_reason.get("preopen_maker_timeout", 0) + 1
                    )
                    return [_sm.CancelOrder(cid, reason="preopen_maker_timeout")]
        return []

    def on_spot_tick(
        self,
        spot_mid: float,
        ts_ns: int,
        book_up: _sm.BookTop | None = None,
        book_dn: _sm.BookTop | None = None,
    ) -> list[_sm.Action]:
        if self._twap_probe is not None and spot_mid > 0.0:
            self._twap_probe.observe(ts_ns, spot_mid, book_up, book_dn)
            self._absorb_twap_probes()
        if book_up is not None and book_dn is not None:
            return self.on_book_update(ts_ns, book_up, book_dn)
        self._now = max(ts_ns, self._now)
        return []

    def on_order_acked(
        self,
        client_order_id: str,
        outcome: _sm.Outcome,
        price: float,
        size: float,
        intent: _sm.OrderIntent,
        ts_ns: int,
    ) -> None:
        self._now = max(ts_ns, self._now)
        self.active_order = _sm.ActiveOrder(
            client_order_id=client_order_id,
            outcome=outcome,
            price=price,
            size=size,
            intent=intent,
            created_ns=self._now,
        )

    def on_order_venue_accepted(self, client_order_id: str, ts_ns: int) -> None:
        self._now = max(ts_ns, self._now)
        if self.active_order is not None and self.active_order.client_order_id == client_order_id:
            self.active_order.accepted_ns = self._now

    def on_taker_submitted(
        self,
        client_order_id: str,
        ts_ns: int,
        shares: float = 0.0,
        intent: _sm.OrderIntent | None = None,
    ) -> None:
        _ = (shares, intent)
        self._pending_taker_id = client_order_id
        self._pending_taker_ns = max(ts_ns, self._now)

    def on_order_canceled(self, client_order_id: str | None = None) -> None:
        if client_order_id in (None, self._pending_taker_id):
            self._pending_taker_id = None
        if self.active_order is not None and client_order_id in (
            None,
            self.active_order.client_order_id,
        ):
            self.active_order = None
        if client_order_id in (None, self._pending_cancel_id):
            self._pending_cancel_id = None

    def on_order_rejected(
        self,
        client_order_id: str | None = None,
        reason: str = "",
        ts_ns: int = 0,
        intent: _sm.OrderIntent | None = None,
    ) -> None:
        _ = (reason, ts_ns, intent)
        self.on_order_canceled(client_order_id)

    def on_fill(
        self,
        outcome: _sm.Outcome,
        qty: float,
        price: float,
        is_taker: bool,
        ts_ns: int,
        fee: float = 0.0,
        client_order_id: str | None = None,
        intent: _sm.OrderIntent | None = None,
        order_closed: bool = True,
    ) -> None:
        _ = intent
        if qty <= 0.0:
            return
        self._now = max(ts_ns, self._now)
        if outcome == "Up":
            self.up_shares += qty
            self.up_cost += qty * price
        else:
            self.dn_shares += qty
            self.dn_cost += qty * price
        self.total_fees += max(0.0, fee)
        self.sizing_frozen = True
        if is_taker:
            self.taker_fills += 1
        else:
            self.maker_fills += 1
        if order_closed:
            if client_order_id in (None, self._pending_taker_id):
                self._pending_taker_id = None
            if self.active_order is not None and client_order_id in (
                None,
                self.active_order.client_order_id,
            ):
                self.active_order = None
            if client_order_id in (None, self._pending_cancel_id):
                self._pending_cancel_id = None

    def on_merge_confirmed(self, merged_shares: float) -> None:
        _ = merged_shares

    def on_merge_complete(self, merged_shares: float) -> None:
        _ = merged_shares

    def set_dynamic_order_size(self, order_size: float, max_net_shares: float) -> None:
        self.effective_order_size = order_size
        self.effective_max_net_shares = max_net_shares

    def set_unfrozen_sizing(self, decision: Any) -> None:
        self.sizing_decision = decision

    def freeze_sizing(self) -> None:
        self.sizing_frozen = True

    def clear_pending_cancel(self, client_order_id: str | None = None) -> None:
        if client_order_id in (None, self._pending_cancel_id):
            self._pending_cancel_id = None

    def pricing_snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "score_price4": self.last_score_price4,
            "rv60_bps": self.last_rv60_bps,
            "signal_version": self.params.signal_version,
            "signal_mode": (
                self.last_score_result.mode if self.last_score_result is not None else None
            ),
            "up_shares": self.up_shares,
            "dn_shares": self.dn_shares,
        }

    def get_metrics(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "up_shares": self.up_shares,
            "dn_shares": self.dn_shares,
            "merged_shares": self.merged_shares,
            "maker_fills": self.maker_fills,
            "taker_fills": self.taker_fills,
            "total_fees": self.total_fees,
            "flips": self.flips,
            "cancels_by_reason": dict(self.cancels_by_reason),
            "blocked_by_reason": dict(self.blocked_by_reason),
        }
