"""Physics-based crypto tail-safety pricer and causal price-stability filter.

Empirical 90-day Polymarket v1+v2 + Binance 1m backtesting showed that naive
point-in-time 95c~98.5c tail sweeping suffers negative ROI (-2.28%/trade) because:
1. Near-the-money high-gamma crypto contracts momentarily touch 95c~97c and snap back.
2. Touch/barrier contracts ("dip to", "reach", "hit") carry ~2x tail breach probability
   via the reflection principle.
3. Flat volatility floors underestimate ETH/SOL tail risk.

This module implements:
- Exact closed-form Student-t (df=4) fat-tail binary & reflection-principle barrier pricing
  anchored on real-time Binance spot + conservative realized hourly volatility
  ``max(sigma_24h, sigma_168h, asset_vol_floor)``.
- Causal 6-hour CLOB price-stability & dwell-time filter (anti-gamma-spike guard).
"""

from __future__ import annotations

import logging
import math
import re
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import httpx

LOG = logging.getLogger("predict.strategies.tail_sweep.pricing")

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
CLOB_PRICES_HISTORY_URL = "https://clob.polymarket.com/prices-history"

#: Conservative hourly realized-vol floors by asset (prevents calm-regime underestimation)
ASSET_VOL_FLOORS: dict[str, float] = {
    "btc": 0.0055,
    "eth": 0.0075,
    "sol": 0.0095,
    "xrp": 0.0095,
    "doge": 0.0110,
    "bnb": 0.0075,
    "hype": 0.0120,
}

BINANCE_SPOT_SYMBOLS: dict[str, str] = {
    "btc": "BTCUSDT",
    "eth": "ETHUSDT",
    "sol": "SOLUSDT",
    "xrp": "XRPUSDT",
    "doge": "DOGEUSDT",
    "bnb": "BNBUSDT",
}

_SYMBOL_ALIASES: tuple[tuple[str, str], ...] = (
    ("bitcoin", "btc"),
    ("btc", "btc"),
    ("ethereum", "eth"),
    ("eth", "eth"),
    ("solana", "sol"),
    ("sol", "sol"),
    ("xrp", "xrp"),
    ("ripple", "xrp"),
    ("dogecoin", "doge"),
    ("doge", "doge"),
    ("bnb", "bnb"),
    ("hyperliquid", "hype"),
    ("hype", "hype"),
)

_ABOVE_RE = re.compile(
    r"(?:above|greater\s+than|over|exceed|higher\s+than|close\s+above|settle\s+above)"
    r"\s+\$?([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_BELOW_RE = re.compile(
    r"(?:below|less\s+than|under|lower\s+than|close\s+below|settle\s+below)"
    r"\s+\$?([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_DIP_RE = re.compile(r"\bdip\s+to\s+\$?([\d,]+(?:\.\d+)?)", re.IGNORECASE)
_REACH_RE = re.compile(r"\b(?:reach|hit)\s+\$?([\d,]+(?:\.\d+)?)", re.IGNORECASE)
_BETWEEN_RE = re.compile(
    r"\bbetween\s+\$?([\d,]+(?:\.\d+)?)\s+and\s+\$?([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CryptoContract:
    """Structured representation of a binary/barrier crypto expiry contract."""

    symbol: str
    kind: str  # "above" | "below" | "dip" | "reach" | "between"
    strike: float
    upper_strike: float | None = None

    @property
    def is_barrier(self) -> bool:
        return self.kind in ("dip", "reach")


@dataclass(frozen=True, slots=True)
class CryptoSafetyVerdict:
    """Result of fat-tail spot+volatility distance-to-strike evaluation."""

    allowed: bool
    reason: str
    symbol: str
    kind: str
    spot: float
    strike: float
    sigma_h: float
    z_safety: float
    p_fair: float
    model_edge: float


@dataclass(frozen=True, slots=True)
class StabilityVerdict:
    """Result of causal pre-entry price stability & dwell-time verification."""

    allowed: bool
    reason: str
    range_window: float
    dwell_hours: float
    sample_count: int


def parse_crypto_contract(question: str) -> CryptoContract | None:
    """Parse underlying symbol, contract kind, and strike(s) from a market question."""
    ql = question.lower()
    sym: str | None = None
    for alias, canonical in _SYMBOL_ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", ql):
            sym = canonical
            break
    if sym is None:
        return None

    m = _BETWEEN_RE.search(question)
    if m:
        k1 = float(m.group(1).replace(",", ""))
        k2 = float(m.group(2).replace(",", ""))
        if k1 > 0 and k2 > 0:
            return CryptoContract(sym, "between", min(k1, k2), max(k1, k2))
    m = _DIP_RE.search(question)
    if m:
        k = float(m.group(1).replace(",", ""))
        if k > 0:
            return CryptoContract(sym, "dip", k)
    m = _REACH_RE.search(question)
    if m:
        k = float(m.group(1).replace(",", ""))
        if k > 0:
            return CryptoContract(sym, "reach", k)
    m = _ABOVE_RE.search(question)
    if m:
        k = float(m.group(1).replace(",", ""))
        if k > 0:
            return CryptoContract(sym, "above", k)
    m = _BELOW_RE.search(question)
    if m:
        k = float(m.group(1).replace(",", ""))
        if k > 0:
            return CryptoContract(sym, "below", k)
    return None


def student_t4_cdf(x: float) -> float:
    """Exact closed-form CDF of Student-t with nu=4 degrees of freedom (unit-free)."""
    # For nu=4: pdf(t) = (3/8) * (1 + t^2/4)^(-5/2)
    # Exact integral: F(x) = 0.5 + 0.5 * (x / sqrt(x^2 + 4)) * (1 + 2 / (x^2 + 4))
    denom_sq = x * x + 4.0
    return 0.5 + 0.5 * (x / math.sqrt(denom_sq)) * (1.0 + 2.0 / denom_sq)


def compute_crypto_safety_metrics(
    contract: CryptoContract,
    *,
    side: str,
    spot: float,
    sigma_h: float,
    hours_to_expiry: float,
) -> tuple[float, float]:
    """Compute ``(z_safety, p_fair)`` via unit-variance Student-t(df=4) + barrier reflection.

    Returns negative ``z_safety`` when spot is on the losing side of the strike or the
    contract direction cannot be safely priced (e.g. buying YES on an un-triggered barrier).
    """
    if spot <= 0.0 or contract.strike <= 0.0 or sigma_h <= 0.0:
        return (-99.0, 0.0)

    denom = sigma_h * math.sqrt(max(hours_to_expiry, 0.25))
    is_barrier = False
    side_u = side.upper()

    if contract.kind == "above":
        z = (
            math.log(spot / contract.strike) / denom
            if side_u == "YES"
            else math.log(contract.strike / spot) / denom
        )
    elif contract.kind == "below":
        z = (
            math.log(contract.strike / spot) / denom
            if side_u == "YES"
            else math.log(spot / contract.strike) / denom
        )
    elif contract.kind == "dip":
        if side_u == "NO":
            z = math.log(spot / contract.strike) / denom
            is_barrier = True
        else:
            # Buying YES on a touch barrier is only safe if already touched
            # (needs path verification)
            return (-99.0, 0.5)
    elif contract.kind == "reach":
        if side_u == "NO":
            z = math.log(contract.strike / spot) / denom
            is_barrier = True
        else:
            return (-99.0, 0.5)
    elif contract.kind == "between" and contract.upper_strike is not None:
        k1, k2 = contract.strike, contract.upper_strike
        if side_u == "NO":
            if spot < k1:
                z = math.log(k1 / spot) / denom
            elif spot > k2:
                z = math.log(spot / k2) / denom
            else:
                z = -1.0
        else:
            if k1 < spot < k2:
                z = min(math.log(spot / k1), math.log(k2 / spot)) / denom
                is_barrier = True
            else:
                z = -1.0
    else:
        return (-99.0, 0.0)

    # Scale standardized z by sqrt(2) because Var(t_4) = 4 / (4 - 2) = 2
    tail_prob = student_t4_cdf(-z * math.sqrt(2.0))
    if is_barrier:
        # Reflection principle: first-passage breach probability ~ 2 * terminal tail probability
        p_fair = max(0.0, min(1.0, 1.0 - 2.0 * tail_prob))
    else:
        p_fair = max(0.0, min(1.0, 1.0 - tail_prob))
    return (z, p_fair)


def evaluate_crypto_tail_safety(
    contract: CryptoContract,
    *,
    side: str,
    spot: float,
    sigma_h: float,
    hours_to_expiry: float,
    unit_cost: float,
    min_z_european: float = 3.5,
    min_z_barrier: float = 4.2,
    min_fair_prob: float = 0.995,
    min_model_edge: float = 0.008,
) -> CryptoSafetyVerdict:
    """Validate whether a crypto tail market has sufficient fat-tail distance & positive EV."""
    eff_sigma = max(sigma_h, ASSET_VOL_FLOORS.get(contract.symbol, 0.0095))
    z, p_fair = compute_crypto_safety_metrics(
        contract,
        side=side,
        spot=spot,
        sigma_h=eff_sigma,
        hours_to_expiry=hours_to_expiry,
    )
    edge = p_fair - unit_cost
    z_req = min_z_barrier if contract.is_barrier else min_z_european

    if z < z_req - 1e-12:
        return CryptoSafetyVerdict(
            allowed=False,
            reason=f"现货距离行权价不足 (z={z:.2f} < {z_req:.1f}σ)",
            symbol=contract.symbol,
            kind=contract.kind,
            spot=spot,
            strike=contract.strike,
            sigma_h=eff_sigma,
            z_safety=round(z, 3),
            p_fair=round(p_fair, 6),
            model_edge=round(edge, 6),
        )
    if p_fair < min_fair_prob - 1e-12:
        return CryptoSafetyVerdict(
            allowed=False,
            reason=f"肥尾公允胜率不足 (P_fair={p_fair * 100:.2f}% < {min_fair_prob * 100:.2f}%)",
            symbol=contract.symbol,
            kind=contract.kind,
            spot=spot,
            strike=contract.strike,
            sigma_h=eff_sigma,
            z_safety=round(z, 3),
            p_fair=round(p_fair, 6),
            model_edge=round(edge, 6),
        )
    if edge < min_model_edge - 1e-12:
        return CryptoSafetyVerdict(
            allowed=False,
            reason=f"扣费肥尾期望优势不足 (edge={edge * 100:+.2f}¢ < {min_model_edge * 100:.2f}¢)",
            symbol=contract.symbol,
            kind=contract.kind,
            spot=spot,
            strike=contract.strike,
            sigma_h=eff_sigma,
            z_safety=round(z, 3),
            p_fair=round(p_fair, 6),
            model_edge=round(edge, 6),
        )
    return CryptoSafetyVerdict(
        allowed=True,
        reason="现货肥尾安全边际通过",
        symbol=contract.symbol,
        kind=contract.kind,
        spot=spot,
        strike=contract.strike,
        sigma_h=eff_sigma,
        z_safety=round(z, 3),
        p_fair=round(p_fair, 6),
        model_edge=round(edge, 6),
    )


def evaluate_price_stability(
    history_pts: list[dict[str, Any]],
    *,
    now_ts: int,
    lookback_hours: float = 6.0,
    max_range: float = 0.030,
    min_dwell_hours: float = 1.0,
    dwell_floor: float = 0.945,
    invert_price: bool = False,
) -> StabilityVerdict:
    """Verify that the target token price has stayed calm and held above ``dwell_floor``.

    ``history_pts`` is a list of ``{"t": unix_ts, "p": price}`` dictionaries (strictly causal:
    any point with ``t > now_ts`` is ignored). Set ``invert_price=True`` if passing YES-token
    history to evaluate the NO side.
    """
    pts: list[tuple[int, float]] = []
    for item in history_pts:
        try:
            ts = int(item["t"])
            px = float(item["p"])
        except (KeyError, TypeError, ValueError):
            continue
        if ts > now_ts:
            continue
        if invert_price:
            px = 1.0 - px
        pts.append((ts, px))
    pts.sort(key=lambda x: x[0])

    cutoff = now_ts - int(lookback_hours * 3600)
    win = [px for ts, px in pts if ts >= cutoff]
    if len(win) < 2:
        return StabilityVerdict(
            allowed=False,
            reason=f"近{lookback_hours:.0f}h CLOB历史点不足({len(win)}个)",
            range_window=0.0,
            dwell_hours=0.0,
            sample_count=len(win),
        )

    rng = max(win) - min(win)
    if rng > max_range + 1e-12:
        return StabilityVerdict(
            allowed=False,
            reason=f"近{lookback_hours:.0f}h振幅过大({rng * 100:.2f}¢ > {max_range * 100:.1f}¢)",
            range_window=round(rng, 6),
            dwell_hours=0.0,
            sample_count=len(win),
        )

    # Measure continuous dwell time above dwell_floor ending at latest point
    latest_ts = pts[-1][0]
    earliest_ok = latest_ts
    ok_pts = 0
    for ts, px in reversed(pts):
        if px >= dwell_floor - 1e-12:
            earliest_ok = ts
            ok_pts += 1
        else:
            break
    dwell_h = (latest_ts - earliest_ok) / 3600.0
    if min_dwell_hours > 0.0 and (dwell_h < min_dwell_hours - 1e-9 or ok_pts < 2):
        return StabilityVerdict(
            allowed=False,
            reason=f"高位驻留不足({dwell_h:.2f}h < {min_dwell_hours:.1f}h，防瞬时尖峰)",
            range_window=round(rng, 6),
            dwell_hours=round(dwell_h, 3),
            sample_count=len(win),
        )

    return StabilityVerdict(
        allowed=True,
        reason="盘口稳定度通过",
        range_window=round(rng, 6),
        dwell_hours=round(dwell_h, 3),
        sample_count=len(win),
    )


def fetch_binance_spot_and_vol(
    http: httpx.Client,
    symbols: set[str] | list[str] | tuple[str, ...],
) -> dict[str, tuple[float, float]]:
    """Fetch live Binance spot price and conservative hourly vol ``max(24h, 168h, floor)``."""
    out: dict[str, tuple[float, float]] = {}
    unique_syms = sorted({s.lower() for s in symbols if s.lower() in BINANCE_SPOT_SYMBOLS})
    for sym in unique_syms:
        pair = BINANCE_SPOT_SYMBOLS[sym]
        try:
            resp = http.get(
                BINANCE_KLINES_URL,
                params={"symbol": pair, "interval": "1h", "limit": 169},
                timeout=10.0,
            )
            resp.raise_for_status()
            rows = resp.json()
        except Exception as exc:
            LOG.warning("拉取 Binance %s 1h K线失败: %s", pair, exc)
            continue
        if not isinstance(rows, list) or len(rows) < 25:
            continue
        closes: list[float] = []
        for row in rows:
            try:
                closes.append(float(row[4]))
            except (IndexError, TypeError, ValueError):
                continue
        if len(closes) < 25 or closes[-1] <= 0.0:
            continue
        spot = closes[-1]
        log_rets = [
            math.log(closes[i] / closes[i - 1])
            for i in range(1, len(closes))
            if closes[i - 1] > 0.0 and closes[i] > 0.0
        ]
        if len(log_rets) < 20:
            continue
        vol_24 = statistics.stdev(log_rets[-24:]) if len(log_rets) >= 24 else 0.0
        vol_168 = statistics.stdev(log_rets) if len(log_rets) >= 2 else 0.0
        floor = ASSET_VOL_FLOORS.get(sym, 0.0095)
        out[sym] = (spot, max(vol_24, vol_168, floor))
    return out


def fetch_clob_price_histories_batch(
    http: httpx.Client,
    asset_ids: list[str],
    *,
    now_ts: int,
    lookback_hours: float = 8.0,
    fidelity: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch recent 10-minute CLOB price histories for candidate tokens concurrently."""
    unique_ids = list(dict.fromkeys(aid for aid in asset_ids if aid))
    if not unique_ids:
        return {}
    start_ts = now_ts - int(max(lookback_hours, 2.0) * 3600)
    out: dict[str, list[dict[str, Any]]] = {}

    def _one(aid: str) -> tuple[str, list[dict[str, Any]]]:
        try:
            resp = http.get(
                CLOB_PRICES_HISTORY_URL,
                params={
                    "market": aid,
                    "startTs": start_ts,
                    "endTs": now_ts,
                    "fidelity": fidelity,
                },
                timeout=10.0,
            )
            if resp.status_code == 200:
                payload = resp.json()
                hist = payload.get("history") if isinstance(payload, dict) else []
                if isinstance(hist, list):
                    return (aid, hist)
        except Exception as exc:
            LOG.debug("拉取 CLOB prices-history 失败 (%s): %s", aid[:12], exc)
        return (aid, [])

    with ThreadPoolExecutor(max_workers=min(8, len(unique_ids))) as pool:
        futs = [pool.submit(_one, aid) for aid in unique_ids]
        for fut in as_completed(futs):
            aid, hist = fut.result()
            out[aid] = hist
    return out
