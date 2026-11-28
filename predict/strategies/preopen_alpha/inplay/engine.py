"""In-play tail-snipe / reversal-salvage decision engine (pure math, no I/O)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..execution import DepthLevel, OrderFill, all_in_unit_cost, polymarket_fee, walk_ask_depth
from .constants import INPLAY_CORE_FEATURES
from .features import BarWindowArrays, PerpWindowArrays, extract_inplay_features_fast
from .mathops import brownian_twap_variance_factor, logit, norm_cdf, sigmoid, student_t_cdf
from .model import (
    _get_inplay_boosters,
    load_inplay_model,
    predict_inplay_prob,
)


@dataclass(slots=True)
class InPlayTailConfig:
    """Risk and signal parameters for real-time In-Play tail/mid-tail snipe decisions."""

    enable_module_a: bool = True  # Losing PreOpen: Salvage + Reverse Flip
    enable_module_b: bool = True  # Empty window: Standalone in-play snipe
    min_secs_left: float = 5.0
    max_secs_left: float = 60.0
    z_v3_60_30_min: float = 1.00  # Hard Chainlink TWAP z floor when secs_left > 30s
    z_v3_30_5_min: float = 0.70  # Hard Chainlink TWAP z floor when secs_left <= 30s
    vol_mode: Literal["legacy_max", "ewma_blend"] = "legacy_max"
    tail_df: int | None = None  # None=Gaussian; 6/8=Student-t fat-tail CDF
    basis_noise_bps: float = 0.0  # Causal Binance-vs-Chainlink basis noise floor (bps)
    vol_5m_mult: float = 0.0  # When >0 (legacy_max), use max(sig_30m, vol_5m_mult * sig_5m)
    min_sig_1m: float = 0.0  # Volatility floor to prevent quiet-chop low-vol illusion
    min_gap_bps: float = 0.0  # Minimum absolute lead vs open_ref (bps) to avoid tie/noise traps
    clob_blend_weight: float = 1.0  # Logit shrinkage vs CLOB mid (1.0=pure physics)
    max_lgbm_upgrade: float = 0.035  # <=0 means LGBM veto-only (never inflates p_cl)
    max_divergence: float = 0.15  # Anti-adverse-selection guard: p_final - ask <= max_divergence
    min_ask: float = 0.70
    max_ask: float = 0.96
    max_spread: float | None = None  # Optional target-side bid-ask spread cap
    max_fee_rate: float | None = None  # Optional hard fee cap (e.g. 0.02 blocks 5% regime)
    min_ev: float = 0.015
    min_net: float = 0.015
    execution_buffer: float = 0.005
    # Short-term anti-falling-knife & cross-asset orderflow guards (validated on real CLOB ticks)
    min_spot_ret_10s_bps: float | None = None  # Signed 10s spot return aligned with side (bps)
    max_adverse_ofi: float | None = None  # Block when opposing spot/perp/BTC OFI exceeds threshold
    max_clob_drop_10s: float | None = None  # Block when CLOB mid fell >X against side in last 10s
    snipe_stake_usdc: float = 10.0
    max_snipe_usdc: float = 15.0
    salvage_min_bid: float = 0.04
    salvage_min_edge: float = 0.015


def eth_legacy_inplay_config(
    *,
    enable_module_a: bool = False,
    enable_module_b: bool = True,
    snipe_stake_usdc: float = 10.0,
) -> InPlayTailConfig:
    """Legacy v1 last-50s high-ask tail-snipe preset (retained for A/B backtest benchmarking)."""
    stake = float(snipe_stake_usdc)
    return InPlayTailConfig(
        enable_module_a=enable_module_a,
        enable_module_b=enable_module_b,
        min_secs_left=5.0,
        max_secs_left=50.0,
        z_v3_60_30_min=1.20,
        z_v3_30_5_min=1.00,
        vol_mode="legacy_max",
        tail_df=6,
        basis_noise_bps=0.85,
        vol_5m_mult=0.85,
        min_sig_1m=0.0007,
        min_gap_bps=5.0,
        clob_blend_weight=1.0,
        max_lgbm_upgrade=0.0,
        max_divergence=0.15,
        min_ask=0.75,
        max_ask=0.96,
        max_spread=0.08,
        max_fee_rate=0.02,
        min_ev=0.020,
        min_net=0.015,
        execution_buffer=0.005,
        snipe_stake_usdc=stake,
        max_snipe_usdc=max(stake, 15.0),
    )


def eth_optimized_inplay_config(
    *,
    enable_module_a: bool = False,
    enable_module_b: bool = True,
    snipe_stake_usdc: float = 10.0,
) -> InPlayTailConfig:
    """Calibrated v2 mid-tail config validated on 2y 1m OOS (105k windows) + real CLOB ticks.

    Key upgrades over v1 legacy:
    - Causal EWMA(hl=5/10) realized volatility replaces the inflated 7bps/m floor (+9% prob bias).
    - Mid-tail sweet spot: secs_left in [20s, 180s], ask in [0.55, 0.88] (drops negative-EV >0.90).
    - Empirical-Bayes CLOB logit shrinkage (w=0.80) + 3.5c EV floor + anti-falling-knife 10s guard.
    """
    stake = float(snipe_stake_usdc)
    return InPlayTailConfig(
        enable_module_a=enable_module_a,
        enable_module_b=enable_module_b,
        min_secs_left=20.0,
        max_secs_left=180.0,
        z_v3_60_30_min=0.30,
        z_v3_30_5_min=0.30,
        vol_mode="ewma_blend",
        tail_df=8,
        basis_noise_bps=0.50,
        vol_5m_mult=0.0,
        min_sig_1m=0.0002,
        min_gap_bps=2.5,
        clob_blend_weight=0.80,
        max_lgbm_upgrade=0.0,
        max_divergence=0.18,
        min_ask=0.55,
        max_ask=0.88,
        max_spread=0.05,
        max_fee_rate=0.02,
        min_ev=0.035,
        min_net=0.020,
        execution_buffer=0.005,
        min_spot_ret_10s_bps=-1.0,
        max_adverse_ofi=0.30,
        snipe_stake_usdc=stake,
        max_snipe_usdc=max(stake, 15.0),
    )


MAJOR_INPLAY_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})


def universal_inplay_config(
    symbol: str,
    *,
    enable_module_a: bool = False,
    enable_module_b: bool = True,
    snipe_stake_usdc: float = 10.0,
) -> InPlayTailConfig:
    """Universal 2-tier liquidity preset for all 5m Chainlink-TWAP60 crypto markets.

    - Majors (BTC, ETH): EWMA(5/10) vol, tail_df=8, clob_blend=0.80, ask [0.55, 0.88], ev>=3.5c.
    - Altcoins (SOL, XRP, BNB, HYPE, DOGE, ...): fatter tail_df=6, basis_noise=1.20 bps,
      clob_blend=0.75, min_sig_1m=4 bps/m, ask [0.58, 0.88], ev>=4.0c, stricter OFI/momentum guard.
    """
    sym = symbol.upper()
    if sym in MAJOR_INPLAY_SYMBOLS:
        return eth_optimized_inplay_config(
            enable_module_a=enable_module_a,
            enable_module_b=enable_module_b,
            snipe_stake_usdc=snipe_stake_usdc,
        )
    stake = float(snipe_stake_usdc)
    return InPlayTailConfig(
        enable_module_a=enable_module_a,
        enable_module_b=enable_module_b,
        min_secs_left=20.0,
        max_secs_left=180.0,
        z_v3_60_30_min=0.45,
        z_v3_30_5_min=0.45,
        vol_mode="ewma_blend",
        tail_df=6,
        basis_noise_bps=1.20,
        vol_5m_mult=0.0,
        min_sig_1m=0.0004,
        min_gap_bps=4.0,
        clob_blend_weight=0.75,
        max_lgbm_upgrade=0.0,
        max_divergence=0.16,
        min_ask=0.58,
        max_ask=0.88,
        max_spread=0.05,
        max_fee_rate=0.02,
        min_ev=0.040,
        min_net=0.020,
        execution_buffer=0.005,
        min_spot_ret_10s_bps=-0.5,
        max_adverse_ofi=0.25,
        snipe_stake_usdc=stake,
        max_snipe_usdc=max(stake, 15.0),
    )


@dataclass(slots=True)
class InPlayMakerShadowConfig:
    """0%-fee passive maker limit-bid shadow config (final-55s TWAP60 lock-in window)."""

    tier: str = "d5c"
    min_secs_left: float = 10.0
    max_secs_left: float = 55.0
    min_known_twap_secs: int = 5
    p_min: float = 0.90
    discount: float = 0.05
    min_limit_px: float = 0.78
    max_limit_px: float = 0.94
    max_fee_rate: float = 0.02
    stake_usdc: float = 10.0
    tail_df: int = 6
    basis_noise_bps: float = 0.85
    vol_5m_mult: float = 0.85
    min_sig_1m: float = 0.0007
    # Anti-falling-knife & microstructure filters (protect low-payout Maker win rate)
    min_gap_bps: float = 6.0  # Minimum live & projected TWAP lead vs open_ref (bps)
    max_divergence: float = 0.08  # CLOB Smart Money veto: p_fair - best_ask <= 0.08
    max_spread: float = 0.05  # Max target-side CLOB bid-ask spread
    min_ask_consensus: float = 0.80  # Require CLOB ask consensus >= 0.80
    max_ask_for_maker: float = 0.96  # Refuse dead 0.99+ books (only catch crashes)
    max_behind_best_bid: float = 0.02  # Never rest >2c behind best_bid (anti-adverse-selection)
    max_twap_retrace: float = 0.45  # Block entry if live price retraced >45% from final-60s peak
    max_adverse_ofi: float = 0.45  # Block entry if Binance 10s Spot/Perp OFI strongly opposes side
    # Cross-asset lead-lag anti-adverse-selection guard (for non-BTC symbols)
    btc_conflict_entry_bps: float = 4.0
    btc_conflict_cancel_bps: float = 8.0
    # Pre-fill adverse-selection remediation (dynamic cancel before fill)
    cancel_edge_floor: float = 0.015
    cancel_p_min: float = 0.84
    # Post-fill extreme-reversal remediation (in-play salvage exit)
    salvage_p_max: float = 0.55
    salvage_min_edge: float = 0.03
    salvage_min_proceeds: float = 1.50
    salvage_min_hold_secs: float = 2.0
    salvage_min_secs_left: float = 5.0


def default_inplay_maker_tiers(
    *, stake_usdc: float = 10.0
) -> tuple[InPlayMakerShadowConfig, ...]:
    """Return parallel 0%-fee Maker shadow A/B tiers: baseline -5c (d5c) & tighter -3c (d3c)."""
    stake = float(stake_usdc)
    return (
        InPlayMakerShadowConfig(tier="d5c", discount=0.05, stake_usdc=stake),
        InPlayMakerShadowConfig(tier="d3c", discount=0.03, stake_usdc=stake),
    )


def maker_tiers_for_symbol(
    symbol: str,
    *,
    stake_usdc: float = 10.0,
) -> tuple[InPlayMakerShadowConfig, ...]:
    """Return liquidity-tiered 0%-fee Maker A/B configs (d5c, d3c, and balanced-odds mid)."""
    sym = symbol.upper()
    stake = float(stake_usdc)
    if sym in MAJOR_INPLAY_SYMBOLS:
        # BTC 5m fee schedule is takerOnly=True (0% maker fee + 20% maker rebate)
        max_fee = 0.06 if sym == "BTC" else 0.02
        return (
            InPlayMakerShadowConfig(
                tier="d5c",
                discount=0.05,
                max_fee_rate=max_fee,
                stake_usdc=stake,
                min_sig_1m=0.0007,
                min_gap_bps=6.0,
            ),
            InPlayMakerShadowConfig(
                tier="d3c",
                discount=0.03,
                max_fee_rate=max_fee,
                stake_usdc=stake,
                min_sig_1m=0.0007,
                min_gap_bps=6.0,
            ),
            InPlayMakerShadowConfig(
                tier="mid",
                min_secs_left=20.0,
                max_secs_left=110.0,
                min_known_twap_secs=0,
                p_min=0.80,
                discount=0.025,
                min_limit_px=0.65,
                max_limit_px=0.88,
                max_fee_rate=max_fee,
                stake_usdc=stake,
                min_sig_1m=0.0007,
                min_gap_bps=6.0,
                min_ask_consensus=0.70,
                max_ask_for_maker=0.90,
                max_behind_best_bid=0.02,
                max_spread=0.04,
                cancel_p_min=0.74,
                salvage_p_max=0.45,
            ),
        )
    return (
        InPlayMakerShadowConfig(
            tier="d5c",
            p_min=0.91,
            discount=0.05,
            max_fee_rate=0.02,
            stake_usdc=stake,
            tail_df=4,
            basis_noise_bps=1.80,
            vol_5m_mult=0.95,
            min_sig_1m=0.0010,
            min_gap_bps=10.0,
        ),
        InPlayMakerShadowConfig(
            tier="d3c",
            p_min=0.91,
            discount=0.03,
            max_fee_rate=0.02,
            stake_usdc=stake,
            tail_df=4,
            basis_noise_bps=1.80,
            vol_5m_mult=0.95,
            min_sig_1m=0.0010,
            min_gap_bps=10.0,
        ),
        InPlayMakerShadowConfig(
            tier="mid",
            min_secs_left=20.0,
            max_secs_left=110.0,
            min_known_twap_secs=0,
            p_min=0.82,
            discount=0.025,
            min_limit_px=0.65,
            max_limit_px=0.88,
            max_fee_rate=0.02,
            stake_usdc=stake,
            tail_df=4,
            basis_noise_bps=1.80,
            vol_5m_mult=0.95,
            min_sig_1m=0.0010,
            min_gap_bps=10.0,
            min_ask_consensus=0.72,
            max_ask_for_maker=0.90,
            max_behind_best_bid=0.02,
            max_spread=0.04,
            cancel_p_min=0.76,
            salvage_p_max=0.45,
        ),
    )


@dataclass(slots=True)
class InPlayMakerQuote:
    """Proposed 0%-fee passive limit bid for shadow tracking on live CLOB ticks."""

    slug: str
    symbol: str
    secs_left: float
    side: Literal["YES", "NO"]
    z_v3: float
    p_fair: float
    best_bid: float
    best_ask: float
    limit_price: float
    shares: float
    stake_usdc: float
    open_ref: float
    live_eff_px: float
    known_twap_secs: int


@dataclass(slots=True)
class InPlayPreOpenPosition:
    """Open PreOpen position held in the current 5m window (for Module A)."""

    side: Literal["YES", "NO"]
    shares: float
    stake_usdc: float
    avg_price: float


@dataclass(slots=True)
class SalvageSellPlan:
    side: Literal["YES", "NO"]
    shares: float
    avg_bid: float
    min_limit_price: float
    net_proceeds_usdc: float
    net_unit_price: float
    expected_gain_vs_hold: float


@dataclass(slots=True)
class InPlayDecision:
    action: Literal["SKIP", "MODULE_A", "MODULE_B"]
    slug: str
    symbol: str
    secs_left: float
    lead_side: Literal["YES", "NO"]
    z_v3: float
    z_30m: float
    p_cl_gauss: float
    p_lgbm: float
    p_final: float
    rev_ask: float | None
    hold_bid: float | None
    expected_ev: float | None
    salvage: SalvageSellPlan | None
    snipe_fill: OrderFill | None
    skip_reason: str | None
    feature_us: float
    lgbm_us: float
    total_compute_us: float
    known_twap_secs: int
    reference_px: float
    open_ref: float
    live_eff_px: float


def walk_orderbook_sell(
    bid_levels: list[tuple[float, float]],
    *,
    shares_to_sell: float,
    min_acceptable_net_px: float,
    fee_rate: float,
    execution_buffer: float = 0.005,
    tick_size: float = 0.01,
) -> SalvageSellPlan | None:
    """Walk descending bid levels to compute conservative FAK salvage proceeds."""
    if not bid_levels or shares_to_sell <= 0.0:
        return None
    rem = float(shares_to_sell)
    filled = 0.0
    gross = 0.0
    worst_px = 0.0
    for px, sz in sorted(bid_levels, key=lambda kv: -kv[0]):
        if not (math.isfinite(px) and math.isfinite(sz)) or px <= 0.0 or sz <= 0.0:
            continue
        net_lvl = px - polymarket_fee(px, fee_rate) - execution_buffer
        if net_lvl < min_acceptable_net_px:
            break
        take = min(rem, sz)
        filled += take
        gross += take * px
        worst_px = px
        rem -= take
        if rem <= 1e-9:
            break
    if filled < shares_to_sell * 0.50 or filled <= 0.0:
        return None
    avg_bid = gross / filled
    net_unit = avg_bid - polymarket_fee(avg_bid, fee_rate) - execution_buffer
    if net_unit < min_acceptable_net_px:
        return None
    min_lim = max(tick_size, round((worst_px - tick_size) / tick_size) * tick_size)
    return SalvageSellPlan(
        side="YES",  # overwritten by caller with actual held side
        shares=round(filled, 4),
        avg_bid=round(avg_bid, 5),
        min_limit_price=round(min_lim, 4),
        net_proceeds_usdc=round(filled * net_unit, 4),
        net_unit_price=round(net_unit, 5),
        expected_gain_vs_hold=0.0,
    )


def compute_ewma_vol_1m(
    closes: np.ndarray,
    *,
    halflife_fast: float = 5.0,
    halflife_slow: float = 10.0,
    min_sig_1m: float = 0.0002,
) -> float:
    """Compute strictly causal blended EWMA 1m realized volatility from close prices.

    Uses equal variance blend of fast (hl=5m) and slow (hl=10m) exponentially weighted
    squared log-returns, validated across 2y 1m OOS (105k windows) + real CLOB ticks
    to eliminate the 30m ghost-spike distortion and +9% probability under-prediction bias.
    """
    arr = np.asarray(closes, dtype=np.float64)
    if arr.size < 3:
        return max(float(min_sig_1m), 1e-4)
    valid = arr[arr > 0.0]
    if valid.size < 3:
        return max(float(min_sig_1m), 1e-4)
    lr = np.diff(np.log(valid))
    lr2 = lr * lr
    if lr2.size == 0:
        return max(float(min_sig_1m), 1e-4)

    def _ewma_var(hl: float) -> float:
        alpha = 1.0 - math.exp(-math.log(2.0) / max(hl, 1.0))
        v = float(lr2[0])
        for x in lr2[1:]:
            v = alpha * float(x) + (1.0 - alpha) * v
        return max(v, 1e-12)

    v_fast = _ewma_var(halflife_fast)
    v_slow = _ewma_var(halflife_slow)
    sig = math.sqrt(0.5 * v_fast + 0.5 * v_slow)
    return max(sig, float(min_sig_1m), 1e-5)


def blend_prob_with_clob_mid(
    p_phys: float,
    clob_mid: float | None,
    weight_model: float,
) -> float:
    """Empirical-Bayes logit shrinkage blending physics fair prob with CLOB consensus mid."""
    w = float(weight_model)
    if clob_mid is None or not math.isfinite(clob_mid) or w >= 0.999:
        return max(0.001, min(0.999, float(p_phys)))
    if w <= 0.001:
        return max(0.001, min(0.999, float(clob_mid)))
    pm = max(0.002, min(0.998, float(p_phys)))
    pc = max(0.002, min(0.998, float(clob_mid)))
    return max(0.001, min(0.999, sigmoid(w * logit(pm) + (1.0 - w) * logit(pc))))


def compute_causal_twap_state(
    *,
    open_ref: float,
    live_eff_px: float,
    known_twap_points: list[float],
    secs_left: float,
    sig_30m_1m: float,
    cl_lag_secs: float = 0.35,
    sig_5m_1m: float | None = None,
    vol_5m_mult: float = 0.0,
    basis_noise_bps: float = 0.0,
    min_sig_1m: float = 0.0,
) -> tuple[float, float, float, int]:
    """Compute causal final-60s TWAP mean, sigma, and signed z_v3 (matching ``forecast.rs``)."""
    n_known = min(59, max(0, len(known_twap_points)))
    if secs_left > 60.0 and n_known == 0:
        mean_final = live_eff_px
        dt_wait = secs_left - 60.0
        var_factor = dt_wait + brownian_twap_variance_factor(60)
    else:
        # Unknown seconds in the final 60s are bounded by both secs_left and (60 - n_known)
        unknown = max(1, min(60 - n_known, int(math.ceil(max(secs_left, 0.5)))))
        if n_known > 0:
            known_sum = sum(known_twap_points[-n_known:])
            mean_final = (known_sum + unknown * live_eff_px) / float(n_known + unknown)
        else:
            mean_final = live_eff_px
        lag = max(0.0, min(5.0, cl_lag_secs))
        eff_unknown = min(60, int(math.ceil(unknown + lag)))
        var_factor = brownian_twap_variance_factor(eff_unknown)

    sig_1m = max(float(sig_30m_1m), max(0.0, float(min_sig_1m)))
    if vol_5m_mult > 0.0 and sig_5m_1m is not None and math.isfinite(sig_5m_1m) and sig_5m_1m > 0.0:
        sig_1m = max(sig_1m, float(vol_5m_mult) * float(sig_5m_1m))
    sig_sec = max(sig_1m / math.sqrt(60.0), 1e-6)
    bm_var = (mean_final * sig_sec) ** 2 * max(var_factor, 1e-6)
    basis_std = abs(open_ref) * max(0.0, float(basis_noise_bps)) * 1e-4
    sigma_final = max(math.sqrt(bm_var + basis_std * basis_std), 1e-6)
    z_signed = (mean_final - open_ref) / sigma_final
    return mean_final, sigma_final, z_signed, n_known


class InPlayTailEngine:
    """Real-time, dual-switch In-Play evaluator (pure decision logic, zero I/O)."""

    def __init__(
        self,
        symbol: str,
        *,
        model: dict[str, Any] | None = None,
        config: InPlayTailConfig | None = None,
        fee_rate: float = 0.01,
        physics_only: bool = False,
    ) -> None:
        self.symbol = symbol.upper()
        self.model: dict[str, Any] | None = (
            None
            if physics_only
            else (model if model is not None else load_inplay_model(self.symbol))
        )
        self.physics_only = bool(physics_only or self.model is None)
        self.config = config or InPlayTailConfig()
        self.fee_rate = float(fee_rate)
        self._feat_buf = np.empty((1, len(INPLAY_CORE_FEATURES)), dtype=np.float32)
        self._triggered_slugs: set[str] = set()
        # Warm up LightGBM booster cache once at init so first live tick is ~25us
        if self.model is not None:
            _get_inplay_boosters(self.model)

    def has_triggered(self, slug: str) -> bool:
        return slug in self._triggered_slugs

    def mark_triggered(self, slug: str) -> None:
        self._triggered_slugs.add(slug)

    def evaluate(
        self,
        *,
        slug: str,
        window_start_ts: int,
        secs_left: float,
        open_ref: float | None,
        open_ref_reliable: bool,
        live_eff_px: float,
        known_twap_points: list[float],
        cl_lag_secs: float,
        spot: BarWindowArrays,
        perp: PerpWindowArrays,
        cross_spot: BarWindowArrays,
        cross_perp: PerpWindowArrays,
        up_asks: list[tuple[float, float]],
        up_bids: list[tuple[float, float]],
        down_asks: list[tuple[float, float]],
        down_bids: list[tuple[float, float]],
        fee_rate: float | None = None,
        min_shares: float = 5.0,
        tick_size: float = 0.01,
        available_cash: float = 1000.0,
        preopen_pos: InPlayPreOpenPosition | None = None,
        cross_open_ref: float | None = None,
        cross_live_eff_px: float | None = None,
        live_sig_1m: float | None = None,
        spot_ret_10s_bps: float | None = None,
        spot_ofi_10s: float | None = None,
        perp_ofi_10s: float | None = None,
        btc_ofi_10s: float | None = None,
        clob_mid_chg_10s: float | None = None,
    ) -> InPlayDecision:
        cfg = self.config
        fee = self.fee_rate if fee_rate is None else float(fee_rate)

        def _skip(
            reason: str,
            *,
            lead_side: Literal["YES", "NO"] = "YES",
            z_v3: float = 0.0,
            z_30m: float = 0.0,
            p_cl: float = 0.5,
            p_lgb: float = 0.5,
            p_fin: float = 0.5,
            rev_ask: float | None = None,
            hold_bid: float | None = None,
            ev: float | None = None,
            feat_us: float = 0.0,
            lgb_us: float = 0.0,
            n_known: int = 0,
            ref_px: float = live_eff_px,
        ) -> InPlayDecision:
            return InPlayDecision(
                action="SKIP",
                slug=slug,
                symbol=self.symbol,
                secs_left=round(secs_left, 3),
                lead_side=lead_side,
                z_v3=round(z_v3, 4),
                z_30m=round(z_30m, 4),
                p_cl_gauss=round(p_cl, 5),
                p_lgbm=round(p_lgb, 5),
                p_final=round(p_fin, 5),
                rev_ask=rev_ask,
                hold_bid=hold_bid,
                expected_ev=ev,
                salvage=None,
                snipe_fill=None,
                skip_reason=reason,
                feature_us=round(feat_us, 1),
                lgbm_us=round(lgb_us, 1),
                total_compute_us=round(feat_us + lgb_us, 1),
                known_twap_secs=n_known,
                reference_px=round(ref_px, 6),
                open_ref=round(open_ref or 0.0, 6),
                live_eff_px=round(live_eff_px, 6),
            )

        if not (cfg.enable_module_a or cfg.enable_module_b):
            return _skip("盘中双开关均已关闭")
        if slug in self._triggered_slugs:
            return _skip("本窗口已触发盘中动作(单窗口限1次)")
        if cfg.max_fee_rate is not None and fee > cfg.max_fee_rate + 1e-9:
            return _skip(f"手续费率过高 ({fee * 100:.2f}% > {cfg.max_fee_rate * 100:.2f}%)")
        if not (cfg.min_secs_left <= secs_left <= cfg.max_secs_left):
            return _skip(
                f"不在盘中判断窗口 [{cfg.min_secs_left:.0f}s,{cfg.max_secs_left:.0f}s]"
            )
        if not open_ref_reliable or open_ref is None or open_ref <= 0.0:
            return _skip("开盘基准价 open_ref 不可靠")
        if live_eff_px <= 0.0 or not math.isfinite(live_eff_px):
            return _skip("实时有效价无效")

        # 1. Fast O(1) feature extraction anchored strictly on Chainlink open_ref & live_eff_px
        feat_row, lead_up_spot, sig_30m_1m, feat_us = extract_inplay_features_fast(
            spot=spot,
            perp=perp,
            cross_spot=cross_spot,
            cross_perp=cross_perp,
            window_start_ts=window_start_ts,
            open_anchor_px=open_ref,
            live_eff_px=live_eff_px,
            cross_open_anchor_px=cross_open_ref,
            cross_live_eff_px=cross_live_eff_px,
            out_buf=self._feat_buf,
        )
        z_30m = float(feat_row[0, 0])
        vol_ratio_5_30 = float(feat_row[0, 22])
        sig_5m_1m = sig_30m_1m * vol_ratio_5_30 if math.isfinite(vol_ratio_5_30) else None
        if live_sig_1m is not None and math.isfinite(live_sig_1m) and live_sig_1m > 0.0:
            sig_5m_1m = max(sig_5m_1m or 0.0, float(live_sig_1m))

        # Select strictly causal 1m volatility estimator
        if cfg.vol_mode == "ewma_blend":
            base_sig_1m = compute_ewma_vol_1m(spot.close, min_sig_1m=cfg.min_sig_1m)
            if live_sig_1m is not None and math.isfinite(live_sig_1m) and live_sig_1m > 0.0:
                # Only triggers on genuine intrabar volatility spikes (>2x closed-bar EWMA),
                # leaving normal-regime EWMA calibration completely untouched.
                base_sig_1m = max(base_sig_1m, 0.50 * float(live_sig_1m))
        else:
            base_sig_1m = sig_30m_1m

        # 2. Causal final-60s TWAP60 Brownian-bridge locking
        mean_final, _sigma_final, z_signed_cl, n_known = compute_causal_twap_state(
            open_ref=open_ref,
            live_eff_px=live_eff_px,
            known_twap_points=known_twap_points,
            secs_left=secs_left,
            sig_30m_1m=base_sig_1m,
            cl_lag_secs=cl_lag_secs,
            sig_5m_1m=sig_5m_1m,
            vol_5m_mult=cfg.vol_5m_mult,
            basis_noise_bps=cfg.basis_noise_bps,
            min_sig_1m=cfg.min_sig_1m,
        )
        lead_up = z_signed_cl >= 0.0
        lead_side: Literal["YES", "NO"] = "YES" if lead_up else "NO"
        z_v3 = abs(z_signed_cl)
        base_cdf = student_t_cdf(z_v3, cfg.tail_df) if cfg.tail_df else norm_cdf(z_v3)
        p_cl_gauss = max(0.001, min(0.999, base_cdf))

        # 3. Optional LightGBM veto inference (~90us) for final-60s regime only;
        # mid-tail windows (>60s) and physics-only coins skip the t=60s LGBM cleanly.
        if self.model is None or secs_left > 60.0:
            p_lgbm = p_cl_gauss
            lgb_us = 0.0
        else:
            p_lgbm_t60, lgb_us = predict_inplay_prob(self.model, feat_row)
            z_twap_t60 = float(feat_row[0, 6])
            p_base_t60 = max(0.001, min(0.999, norm_cdf(z_twap_t60)))
            lgbm_delta_logit = logit(p_lgbm_t60) - logit(p_base_t60)
            time_weight = math.sqrt(max(min(secs_left, 60.0), 1.0) / 60.0)
            eff_delta = (
                min(0.0, lgbm_delta_logit) if cfg.max_lgbm_upgrade <= 0.0 else lgbm_delta_logit
            )
            p_lgbm = max(
                0.001,
                min(0.999, sigmoid(logit(p_cl_gauss) + time_weight * eff_delta)),
            )

        # 4. Determine module eligibility (strictly mutually exclusive!)
        if preopen_pos is not None:
            if preopen_pos.side == lead_side:
                return _skip(
                    "开盘前持仓处于顺风，继续持有到期",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=p_cl_gauss,
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )
            if not cfg.enable_module_a:
                return _skip(
                    "模块A已关闭",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=p_cl_gauss,
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )
            target_action: Literal["MODULE_A", "MODULE_B"] = "MODULE_A"
        else:
            if not cfg.enable_module_b:
                return _skip(
                    "模块B已关闭",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=p_cl_gauss,
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )
            target_action = "MODULE_B"

        # 5. Hard safety gates (v3.rs + real CLOB audit)
        # 5a. Spot agrees with TWAP direction (prevent TWAP inertia trap!)
        spot_agrees = (live_eff_px > open_ref) if lead_up else (live_eff_px < open_ref)
        if not spot_agrees or (lead_up_spot != lead_up):
            return _skip(
                "现货与TWAP方向背离(防惯性骗炮)",
                lead_side=lead_side,
                z_v3=z_v3,
                z_30m=z_30m,
                p_cl=p_cl_gauss,
                p_lgb=p_lgbm,
                p_fin=min(p_cl_gauss, p_lgbm),
                feat_us=feat_us,
                lgb_us=lgb_us,
                n_known=n_known,
                ref_px=mean_final,
            )

        # 5a-2. Minimum absolute gap vs open_ref (eliminates tie/rounding & late-second noise)
        if cfg.min_gap_bps > 0.0:
            live_gap_bps = abs(live_eff_px - open_ref) / open_ref * 10000.0
            twap_gap_bps = abs(mean_final - open_ref) / open_ref * 10000.0
            if min(live_gap_bps, twap_gap_bps) < cfg.min_gap_bps:
                return _skip(
                    f"偏离安全垫不足(spot={live_gap_bps:.1f}bps, twap={twap_gap_bps:.1f}bps "
                    f"< {cfg.min_gap_bps:.1f}bps)",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=min(p_cl_gauss, p_lgbm),
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )

        # 5b. Hard Chainlink z_v3 threshold (eliminates anchor-drift adverse selection)
        z_need = cfg.z_v3_60_30_min if secs_left > 30.0 else cfg.z_v3_30_5_min
        if z_v3 < z_need:
            return _skip(
                f"Chainlink z_v3={z_v3:.2f} < {z_need:.2f}",
                lead_side=lead_side,
                z_v3=z_v3,
                z_30m=z_30m,
                p_cl=p_cl_gauss,
                p_lgb=p_lgbm,
                p_fin=min(p_cl_gauss, p_lgbm),
                feat_us=feat_us,
                lgb_us=lgb_us,
                n_known=n_known,
                ref_px=mean_final,
            )

        # 5b-2. Short-term anti-falling-knife & cross-asset orderflow guards
        side_sign = 1.0 if lead_up else -1.0
        if (
            cfg.min_spot_ret_10s_bps is not None
            and spot_ret_10s_bps is not None
            and math.isfinite(spot_ret_10s_bps)
        ):
            aligned_ret_10s = side_sign * float(spot_ret_10s_bps)
            if aligned_ret_10s < cfg.min_spot_ret_10s_bps:
                return _skip(
                    f"10s现货动量逆向回撤 ({aligned_ret_10s:+.1f}bps "
                    f"< {cfg.min_spot_ret_10s_bps:+.1f}bps)",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=min(p_cl_gauss, p_lgbm),
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )

        if cfg.max_adverse_ofi is not None and cfg.max_adverse_ofi > 0.0:
            for ofi_name, ofi_val in (
                ("spot", spot_ofi_10s),
                ("perp", perp_ofi_10s),
                ("btc", btc_ofi_10s),
            ):
                if ofi_val is None or not math.isfinite(ofi_val):
                    continue
                aligned_ofi = side_sign * float(ofi_val)
                if aligned_ofi < -cfg.max_adverse_ofi:
                    return _skip(
                        f"短线订单流({ofi_name})逆向压制 "
                        f"({aligned_ofi:+.2f} < {-cfg.max_adverse_ofi:+.2f})",
                        lead_side=lead_side,
                        z_v3=z_v3,
                        z_30m=z_30m,
                        p_cl=p_cl_gauss,
                        p_lgb=p_lgbm,
                        p_fin=min(p_cl_gauss, p_lgbm),
                        feat_us=feat_us,
                        lgb_us=lgb_us,
                        n_known=n_known,
                        ref_px=mean_final,
                    )

        if (
            cfg.max_clob_drop_10s is not None
            and cfg.max_clob_drop_10s > 0.0
            and clob_mid_chg_10s is not None
            and math.isfinite(clob_mid_chg_10s)
        ):
            aligned_mid_chg = side_sign * float(clob_mid_chg_10s)
            if aligned_mid_chg < -cfg.max_clob_drop_10s:
                return _skip(
                    f"盘口近10s逆向急跌 ({aligned_mid_chg:+.3f} < {-cfg.max_clob_drop_10s:+.3f})",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=min(p_cl_gauss, p_lgbm),
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )

        # 5c. Asymmetric probability fusion:
        # LGBM residual may freely veto/downgrade (vol shock / pullback trap),
        # while upward upgrade over Chainlink Brownian-bridge is capped at max_lgbm_upgrade.
        if p_lgbm < p_cl_gauss:
            p_final = p_lgbm
        elif cfg.max_lgbm_upgrade <= 0.0:
            p_final = p_cl_gauss
        else:
            p_final = min(p_lgbm, min(0.995, p_cl_gauss + cfg.max_lgbm_upgrade))

        rev_asks = up_asks if lead_side == "YES" else down_asks
        rev_bids = up_bids if lead_side == "YES" else down_bids
        hold_bids = down_bids if lead_side == "YES" else up_bids
        best_rev_ask = min((px for px, sz in rev_asks if sz > 0.0), default=None)
        best_rev_bid = max((px for px, sz in rev_bids if sz > 0.0), default=None)
        best_hold_bid = max((px for px, sz in hold_bids if sz > 0.0), default=None)

        # 5d. Empirical-Bayes CLOB logit shrinkage (guards against overconfident tail errors)
        if (
            0.0 < cfg.clob_blend_weight < 1.0
            and best_rev_bid is not None
            and best_rev_ask is not None
            and best_rev_bid > 0.0
            and best_rev_ask > best_rev_bid
        ):
            rev_mid = 0.5 * (best_rev_bid + best_rev_ask)
            p_final = blend_prob_with_clob_mid(p_final, rev_mid, cfg.clob_blend_weight)

        # 6. Evaluate Step 1 (Salvage old losing position for Module A)
        salvage_plan: SalvageSellPlan | None = None
        if target_action == "MODULE_A" and preopen_pos is not None and best_hold_bid is not None:
            p_hold_true = 1.0 - p_final
            min_salvage_net = p_hold_true + cfg.salvage_min_edge
            if best_hold_bid >= cfg.salvage_min_bid:
                plan = walk_orderbook_sell(
                    hold_bids,
                    shares_to_sell=preopen_pos.shares,
                    min_acceptable_net_px=min_salvage_net,
                    fee_rate=fee,
                    execution_buffer=cfg.execution_buffer,
                    tick_size=tick_size,
                )
                if plan is not None:
                    plan.side = preopen_pos.side
                    plan.expected_gain_vs_hold = round(
                        plan.shares * (plan.net_unit_price - p_hold_true), 4
                    )
                    salvage_plan = plan

        # 7. Evaluate Step 2 (Snipe / Flip buy on leading side)
        snipe_fill: OrderFill | None = None
        ev_final: float | None = None
        snipe_skip_reason: str | None = None

        if best_rev_ask is None:
            snipe_skip_reason = "反向盘口无卖盘深度"
        elif not (cfg.min_ask <= best_rev_ask <= cfg.max_ask):
            snipe_skip_reason = (
                f"卖一价 {best_rev_ask:.3f} 超出安全区间 [{cfg.min_ask:.2f},{cfg.max_ask:.2f}]"
            )
        elif (
            cfg.max_spread is not None
            and best_rev_bid is not None
            and (best_rev_ask - best_rev_bid) > cfg.max_spread + 1e-9
        ):
            snipe_skip_reason = (
                f"目标侧盘口点差过大 ({best_rev_ask - best_rev_bid:.3f} > {cfg.max_spread:.2f})"
            )
        elif (p_final - best_rev_ask) > cfg.max_divergence:
            snipe_skip_reason = (
                f"模型与盘口分歧过大 ({p_final:.3f}-{best_rev_ask:.3f}"
                f">{cfg.max_divergence:.2f} 防逆向选择)"
            )
        else:
            unit_top = all_in_unit_cost(best_rev_ask, fee, cfg.execution_buffer)
            if (1.0 - unit_top) < cfg.min_net:
                snipe_skip_reason = f"毛净利空间不足 ({1.0 - unit_top:.4f} < {cfg.min_net:.4f})"
            elif (p_final - unit_top) < cfg.min_ev:
                snipe_skip_reason = f"融合EV不足 ({p_final - unit_top:+.4f} < {cfg.min_ev:.4f})"
            else:
                target_usdc = min(cfg.snipe_stake_usdc, cfg.max_snipe_usdc)
                # Salvage cash becomes immediately reusable if Module A also sells old position
                eff_cash = available_cash + (
                    salvage_plan.net_proceeds_usdc if salvage_plan else 0.0
                )
                depth_levels = [
                    DepthLevel(price=px, size=sz)
                    for px, sz in rev_asks
                    if px <= best_rev_ask + 0.04 and sz > 0.0
                ]
                fill = walk_ask_depth(
                    depth_levels,
                    target_usdc=target_usdc,
                    min_shares=min_shares,
                    available_cash=eff_cash,
                    p_lead=p_final,
                    fee_rate=fee,
                    min_ev=cfg.min_ev,
                    max_ask=cfg.max_ask,
                    max_depth_fraction=0.50,
                    tick_buffer=tick_size,
                    execution_buffer=cfg.execution_buffer,
                )
                if fill is not None:
                    eff_unit = all_in_unit_cost(fill.avg_price, fee, cfg.execution_buffer)
                    if (1.0 - eff_unit) >= cfg.min_net:
                        snipe_fill = fill
                        ev_final = round(p_final - eff_unit, 5)
                    else:
                        snipe_skip_reason = "逐档扫盘后毛净利空间不足"
                else:
                    snipe_skip_reason = "逐档扫盘深度不足或滑点后EV不达标"

        if salvage_plan is None and snipe_fill is None:
            return _skip(
                snipe_skip_reason or "无可执行平仓或捡漏机会",
                lead_side=lead_side,
                z_v3=z_v3,
                z_30m=z_30m,
                p_cl=p_cl_gauss,
                p_lgb=p_lgbm,
                p_fin=p_final,
                rev_ask=best_rev_ask,
                hold_bid=best_hold_bid,
                ev=ev_final,
                feat_us=feat_us,
                lgb_us=lgb_us,
                n_known=n_known,
                ref_px=mean_final,
            )

        return InPlayDecision(
            action=target_action,
            slug=slug,
            symbol=self.symbol,
            secs_left=round(secs_left, 3),
            lead_side=lead_side,
            z_v3=round(z_v3, 4),
            z_30m=round(z_30m, 4),
            p_cl_gauss=round(p_cl_gauss, 5),
            p_lgbm=round(p_lgbm, 5),
            p_final=round(p_final, 5),
            rev_ask=best_rev_ask,
            hold_bid=best_hold_bid,
            expected_ev=ev_final,
            salvage=salvage_plan,
            snipe_fill=snipe_fill,
            skip_reason=None,
            feature_us=round(feat_us, 1),
            lgbm_us=round(lgb_us, 1),
            total_compute_us=round(feat_us + lgb_us, 1),
            known_twap_secs=n_known,
            reference_px=round(mean_final, 6),
            open_ref=round(open_ref, 6),
            live_eff_px=round(live_eff_px, 6),
        )


def evaluate_inplay_maker_bid(
    *,
    slug: str,
    symbol: str,
    secs_left: float,
    open_ref: float | None,
    open_ref_reliable: bool,
    live_eff_px: float,
    known_twap_points: list[float],
    cl_lag_secs: float,
    sig_30m_1m: float,
    sig_5m_1m: float | None,
    up_best_bid: float | None,
    up_best_ask: float | None,
    down_best_bid: float | None,
    down_best_ask: float | None,
    fee_rate: float = 0.01,
    tick_size: float = 0.01,
    config: InPlayMakerShadowConfig | None = None,
    btc_lead_bps: float | None = None,
    spot_ofi_10s: float | None = None,
    perp_ofi_10s: float | None = None,
) -> InPlayMakerQuote | None:
    """Evaluate a 0%-fee passive maker resting bid quote (never crosses the spread)."""
    cfg = config or InPlayMakerShadowConfig()
    if fee_rate > cfg.max_fee_rate + 1e-9:
        return None
    if not (cfg.min_secs_left <= secs_left <= cfg.max_secs_left):
        return None
    if not open_ref_reliable or open_ref is None or open_ref <= 0.0:
        return None
    if live_eff_px <= 0.0 or not math.isfinite(live_eff_px):
        return None

    mean_fin, _sig_fin, z_signed, n_known = compute_causal_twap_state(
        open_ref=open_ref,
        live_eff_px=live_eff_px,
        known_twap_points=known_twap_points,
        secs_left=secs_left,
        sig_30m_1m=sig_30m_1m,
        cl_lag_secs=cl_lag_secs,
        sig_5m_1m=sig_5m_1m,
        vol_5m_mult=cfg.vol_5m_mult,
        basis_noise_bps=cfg.basis_noise_bps,
        min_sig_1m=cfg.min_sig_1m,
    )
    if n_known < cfg.min_known_twap_secs:
        return None
    lead_up = z_signed >= 0.0
    spot_agrees = (live_eff_px > open_ref) if lead_up else (live_eff_px < open_ref)
    if not spot_agrees:
        return None

    # 1. Minimum absolute gap floor (bps) on both live spot and projected final TWAP
    if cfg.min_gap_bps > 0.0:
        live_gap_bps = abs(live_eff_px - open_ref) / open_ref * 10000.0
        twap_gap_bps = abs(mean_fin - open_ref) / open_ref * 10000.0
        if min(live_gap_bps, twap_gap_bps) < cfg.min_gap_bps:
            return None

    # 2. Spike exhaustion / mean-reversion pullback filter over known final-60s TWAP window
    if cfg.max_twap_retrace > 0.0 and known_twap_points:
        if lead_up:
            peak_adv = max(max(known_twap_points), live_eff_px) - open_ref
            cur_adv = live_eff_px - open_ref
        else:
            peak_adv = open_ref - min(min(known_twap_points), live_eff_px)
            cur_adv = open_ref - live_eff_px
        if peak_adv > 0.0:
            retrace_frac = max(0.0, (peak_adv - cur_adv) / peak_adv)
            if retrace_frac > cfg.max_twap_retrace:
                return None

    side: Literal["YES", "NO"] = "YES" if lead_up else "NO"

    # 3. Binance 10s Spot/Perp orderflow imbalance (OFI) anti-adverse-selection filter
    if cfg.max_adverse_ofi > 0.0:
        for ofi_val in (spot_ofi_10s, perp_ofi_10s):
            if ofi_val is None or not math.isfinite(ofi_val):
                continue
            if side == "YES" and ofi_val <= -cfg.max_adverse_ofi:
                return None
            if side == "NO" and ofi_val >= cfg.max_adverse_ofi:
                return None

    # 4. BTC cross-asset lead-lag conflict filter (for non-BTC symbols)
    if (
        symbol.upper() != "BTC"
        and btc_lead_bps is not None
        and math.isfinite(btc_lead_bps)
        and cfg.btc_conflict_entry_bps > 0.0
    ):
        if side == "NO" and btc_lead_bps >= cfg.btc_conflict_entry_bps:
            return None
        if side == "YES" and btc_lead_bps <= -cfg.btc_conflict_entry_bps:
            return None

    z_v3 = abs(z_signed)
    p_fair = max(0.001, min(0.999, student_t_cdf(z_v3, cfg.tail_df)))
    if p_fair < cfg.p_min:
        return None

    best_bid = up_best_bid if lead_up else down_best_bid
    best_ask = up_best_ask if lead_up else down_best_ask
    if best_bid is None or best_ask is None or best_bid <= 0.0 or best_ask <= best_bid:
        return None

    # 5. CLOB Smart Money veto: consensus, spread, dead-book cap, and fair-vs-ask divergence guards
    if cfg.min_ask_consensus > 0.0 and best_ask < cfg.min_ask_consensus - 1e-9:
        return None
    if cfg.max_ask_for_maker > 0.0 and best_ask > cfg.max_ask_for_maker + 1e-9:
        return None
    if cfg.max_spread > 0.0 and (best_ask - best_bid) > cfg.max_spread + 1e-9:
        return None
    if cfg.max_divergence > 0.0 and (p_fair - best_ask) > cfg.max_divergence + 1e-9:
        return None

    tick = max(float(tick_size), 0.001)
    # Passive post-only bid: never cross the spread (strictly <= best_bid and <= best_ask - tick)
    raw_lim = min(best_bid, best_ask - tick, p_fair - cfg.discount)
    limit_px = round(math.floor((raw_lim + 1e-12) / tick) * tick, 4)
    if not (cfg.min_limit_px <= limit_px <= cfg.max_limit_px):
        return None
    if cfg.max_behind_best_bid >= 0.0 and (best_bid - limit_px) > cfg.max_behind_best_bid + 1e-9:
        return None

    shares = round(cfg.stake_usdc / limit_px, 4)
    return InPlayMakerQuote(
        slug=slug,
        symbol=symbol.upper(),
        secs_left=round(secs_left, 3),
        side=side,
        z_v3=round(z_v3, 4),
        p_fair=round(p_fair, 5),
        best_bid=round(best_bid, 4),
        best_ask=round(best_ask, 4),
        limit_price=limit_px,
        shares=shares,
        stake_usdc=round(cfg.stake_usdc, 4),
        open_ref=round(open_ref, 6),
        live_eff_px=round(live_eff_px, 6),
        known_twap_secs=n_known,
    )


def compute_inplay_side_win_prob(
    *,
    side: Literal["YES", "NO"],
    secs_left: float,
    open_ref: float,
    live_eff_px: float,
    known_twap_points: list[float],
    cl_lag_secs: float,
    sig_30m_1m: float,
    sig_5m_1m: float | None,
    config: InPlayMakerShadowConfig,
) -> tuple[float, float, bool]:
    """Return (p_side_win, z_signed_for_side, spot_agrees_side) via causal Student-t TWAP60."""
    _mean_fin, _sig_fin, z_signed_up, _n_known = compute_causal_twap_state(
        open_ref=open_ref,
        live_eff_px=live_eff_px,
        known_twap_points=known_twap_points,
        secs_left=secs_left,
        sig_30m_1m=sig_30m_1m,
        cl_lag_secs=cl_lag_secs,
        sig_5m_1m=sig_5m_1m,
        vol_5m_mult=config.vol_5m_mult,
        basis_noise_bps=config.basis_noise_bps,
        min_sig_1m=config.min_sig_1m,
    )
    if side == "YES":
        z_side = z_signed_up
        spot_agrees = live_eff_px > open_ref
    else:
        z_side = -z_signed_up
        spot_agrees = live_eff_px < open_ref
    p_side = max(0.001, min(0.999, student_t_cdf(z_side, config.tail_df)))
    return p_side, z_side, spot_agrees

