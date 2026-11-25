"""Causal scheduled macroeconomic calendar & volatility-shock tilt damping for preopen-alpha-5m.

Strictly separates:
1. ``SCHEDULED_MACRO_EVENTS``: 100% causal, publicly pre-scheduled release timestamps
   (FOMC rate decisions, FOMC minutes, US CPI, US NFP, US national elections) known
   months in advance. Safe for both historical walk-forward backtests and live inference.
2. ``MAJOR_REGIME_NODES``: Ex-post historical crypto & macro milestone annotations used
   ONLY for regime attribution and stress-test reporting (never used as model features).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

DEFAULT_VOL_SHOCK_TAU = 0.40
DEFAULT_VOL_SHOCK_GAMMA = 1.50
DEFAULT_JUMP_15M_TAU = 3.50
DEFAULT_JUMP_15M_GAMMA = 0.25
DEFAULT_MACRO_SHOCK_MULT = 0.70
DEFAULT_MACRO_PRE_MINS = 5.0
DEFAULT_MACRO_POST_MINS = 30.0


@dataclass(frozen=True, slots=True)
class ScheduledMacroEvent:
    ts_iso: str
    ts_sec: int
    category: str
    label: str


@dataclass(frozen=True, slots=True)
class MacroEventStatus:
    in_shock_window: bool
    macro_mult: float
    active_event: str | None
    next_event: str | None
    mins_to_next: float | None
    mins_since_prev: float | None


def _parse_iso_sec(ts_iso: str) -> int:
    return int(datetime.fromisoformat(ts_iso.replace("Z", "+00:00")).astimezone(UTC).timestamp())


# Publicly scheduled US macro releases (2025-11 -> 2027-03).
# US EDT = UTC-4 (2nd Sunday Mar -> 1st Sunday Nov); EST = UTC-5 otherwise.
# FOMC decisions & minutes: 14:00 ET (18:00Z EDT / 19:00Z EST)
# US CPI & NFP (BLS):       08:30 ET (12:30Z EDT / 13:30Z EST)
_RAW_SCHEDULED_EVENTS: tuple[tuple[str, str, str], ...] = (
    # --- Late 2025 (covers 180d lookback warmup for May 2026 OOS) ---
    ("2025-12-05T13:30:00Z", "NFP", "Nov 2025 NFP"),
    ("2025-12-10T13:30:00Z", "CPI", "Nov 2025 CPI"),
    ("2025-12-10T19:00:00Z", "FOMC", "Dec 2025 FOMC Decision"),
    ("2025-12-30T19:00:00Z", "FOMC_MIN", "Dec 2025 FOMC Minutes"),
    # --- 2026 FOMC Rate Decisions (Federal Reserve official calendar) ---
    ("2026-01-28T19:00:00Z", "FOMC", "FOMC Hold 3.50-3.75% (10-2)"),
    ("2026-03-18T18:00:00Z", "FOMC", "FOMC Hold 3.50-3.75% (11-1)"),
    ("2026-04-29T18:00:00Z", "FOMC", "FOMC Hold 3.50-3.75% (8-4 hawkish)"),
    ("2026-06-17T18:00:00Z", "FOMC", "FOMC Hold (Warsh 1st, easing bias removed)"),
    ("2026-07-29T18:00:00Z", "FOMC", "FOMC Hold (9-3, 3 hike dissents)"),
    ("2026-09-16T18:00:00Z", "FOMC", "FOMC +25bp Hike -> 3.75-4.00% (12-0)"),
    ("2026-10-28T18:00:00Z", "FOMC", "FOMC Hold 3.75-4.00% (10-2 hawkish)"),
    ("2026-12-09T19:00:00Z", "FOMC", "Dec 2026 FOMC Decision"),
    # --- 2026 FOMC Minutes ---
    ("2026-02-18T19:00:00Z", "FOMC_MIN", "Jan 2026 FOMC Minutes"),
    ("2026-04-08T18:00:00Z", "FOMC_MIN", "Mar 2026 FOMC Minutes"),
    ("2026-05-20T18:00:00Z", "FOMC_MIN", "Apr 2026 FOMC Minutes"),
    ("2026-07-08T18:00:00Z", "FOMC_MIN", "Jun 2026 FOMC Minutes"),
    ("2026-08-19T18:00:00Z", "FOMC_MIN", "Jul 2026 FOMC Minutes"),
    ("2026-10-07T18:00:00Z", "FOMC_MIN", "Sep 2026 FOMC Minutes"),
    ("2026-11-18T19:00:00Z", "FOMC_MIN", "Oct 2026 FOMC Minutes"),
    ("2026-12-30T19:00:00Z", "FOMC_MIN", "Dec 2026 FOMC Minutes"),
    # --- 2026 US CPI (BLS official calendar) ---
    ("2026-01-13T13:30:00Z", "CPI", "Dec 2025 CPI"),
    ("2026-02-13T13:30:00Z", "CPI", "Jan 2026 CPI"),
    ("2026-03-11T12:30:00Z", "CPI", "Feb 2026 CPI"),
    ("2026-04-10T12:30:00Z", "CPI", "Mar 2026 CPI"),
    ("2026-05-12T12:30:00Z", "CPI", "Apr 2026 CPI"),
    ("2026-06-10T12:30:00Z", "CPI", "May 2026 CPI"),
    ("2026-07-14T12:30:00Z", "CPI", "Jun 2026 CPI"),
    ("2026-08-12T12:30:00Z", "CPI", "Jul 2026 CPI"),
    ("2026-09-11T12:30:00Z", "CPI", "Aug 2026 CPI"),
    ("2026-10-14T12:30:00Z", "CPI", "Sep 2026 CPI"),
    ("2026-11-10T13:30:00Z", "CPI", "Oct 2026 CPI"),
    ("2026-12-10T13:30:00Z", "CPI", "Nov 2026 CPI"),
    # --- 2026 US NFP (BLS official calendar) ---
    ("2026-01-09T13:30:00Z", "NFP", "Dec 2025 NFP"),
    ("2026-02-11T13:30:00Z", "NFP", "Jan 2026 NFP"),
    ("2026-03-06T13:30:00Z", "NFP", "Feb 2026 NFP"),
    ("2026-04-03T12:30:00Z", "NFP", "Mar 2026 NFP"),
    ("2026-05-08T12:30:00Z", "NFP", "Apr 2026 NFP"),
    ("2026-06-05T12:30:00Z", "NFP", "May 2026 NFP"),
    ("2026-07-02T12:30:00Z", "NFP", "Jun 2026 NFP"),
    ("2026-08-07T12:30:00Z", "NFP", "Jul 2026 NFP"),
    ("2026-09-04T12:30:00Z", "NFP", "Aug 2026 NFP"),
    ("2026-10-02T12:30:00Z", "NFP", "Sep 2026 NFP"),
    ("2026-11-06T13:30:00Z", "NFP", "Oct 2026 NFP"),
    ("2026-12-04T13:30:00Z", "NFP", "Nov 2026 NFP"),
    # --- 2026 US Midterm Election Night ---
    ("2026-11-04T00:00:00Z", "ELECTION", "US Midterm Election Results"),
    # --- Early 2027 Scheduled Releases (live forward coverage) ---
    ("2027-01-08T13:30:00Z", "NFP", "Dec 2026 NFP"),
    ("2027-01-13T13:30:00Z", "CPI", "Dec 2026 CPI"),
    ("2027-01-27T19:00:00Z", "FOMC", "Jan 2027 FOMC Decision"),
    ("2027-02-05T13:30:00Z", "NFP", "Jan 2027 NFP"),
    ("2027-02-10T13:30:00Z", "CPI", "Jan 2027 CPI"),
    ("2027-03-05T13:30:00Z", "NFP", "Feb 2027 NFP"),
    ("2027-03-10T12:30:00Z", "CPI", "Feb 2027 CPI"),
    ("2027-03-17T18:00:00Z", "FOMC", "Mar 2027 FOMC Decision"),
)

SCHEDULED_MACRO_EVENTS: tuple[ScheduledMacroEvent, ...] = tuple(
    sorted(
        (
            ScheduledMacroEvent(
                ts_iso=ts_iso,
                ts_sec=_parse_iso_sec(ts_iso),
                category=cat,
                label=lbl,
            )
            for ts_iso, cat, lbl in _RAW_SCHEDULED_EVENTS
        ),
        key=lambda ev: ev.ts_sec,
    )
)
_SCHEDULED_TS_ARR = np.array([ev.ts_sec for ev in SCHEDULED_MACRO_EVENTS], dtype=np.int64)

# Ex-post historical major regime nodes (May–Nov 2026) for attribution/reporting ONLY.
MAJOR_REGIME_NODES: tuple[tuple[str, str, str], ...] = (
    ("2026-06-02T12:00:00Z", "CRYPTO", "$1.86B 多头连环爆仓，BTC 跌破 $70k"),
    ("2026-06-10T12:30:00Z", "MACRO", "美国 5 月 CPI 4.2% YoY"),
    ("2026-06-17T18:00:00Z", "MACRO", "FOMC 维持利率（Warsh 首秀移除宽松措辞）"),
    ("2026-07-29T18:00:00Z", "MACRO", "FOMC 9-3 维持利率（3 名鹰派投票加息）"),
    ("2026-08-19T18:00:00Z", "CRYPTO", "$2.99B 历史级空头轧空 + 财政流动性放水"),
    ("2026-09-16T18:00:00Z", "MACRO", "FOMC 一致投票加息 +25bp 至 3.75%-4.00%"),
    ("2026-09-24T06:00:00Z", "CRYPTO", "Bitget $387.5M 与 Liquid $320M 安全事件"),
    ("2026-10-15T12:00:00Z", "CRYPTO", "MSCI 通过非经营数字资产金库公司新规"),
    ("2026-10-28T18:00:00Z", "MACRO", "FOMC 10-2 暂停加息（2 名鹰派异议）"),
    ("2026-10-29T12:00:00Z", "CRYPTO", "Binance $6.3B 史上最大黑客事件"),
    ("2026-11-04T00:00:00Z", "MACRO", "美国中期选举（民主党赢得参众两院）"),
    ("2026-11-11T16:00:00Z", "CRYPTO", "MSCI 确认剔除 Strategy (MSTR) 与 Metaplanet"),
    ("2026-11-18T19:00:00Z", "MACRO", "10 月 FOMC 鹰派纪要（12 月加息概率升至 95%）"),
    ("2026-11-20T14:00:00Z", "CRYPTO", "Anthropic $2T IPO 抽血 + IBIT 创纪录流出，BTC 探底 $55.4k"),
)


def macro_event_status(
    ts_sec: int,
    *,
    pre_mins: float = DEFAULT_MACRO_PRE_MINS,
    post_mins: float = DEFAULT_MACRO_POST_MINS,
    shock_mult: float = DEFAULT_MACRO_SHOCK_MULT,
) -> MacroEventStatus:
    """Return strictly causal scheduled macro event proximity & damping multiplier."""
    idx_next = int(np.searchsorted(_SCHEDULED_TS_ARR, ts_sec, side="left"))
    idx_prev = int(np.searchsorted(_SCHEDULED_TS_ARR, ts_sec, side="right")) - 1

    mins_to_next: float | None = None
    next_label: str | None = None
    if idx_next < len(SCHEDULED_MACRO_EVENTS):
        ev_n = SCHEDULED_MACRO_EVENTS[idx_next]
        mins_to_next = (ev_n.ts_sec - ts_sec) / 60.0
        next_label = f"{ev_n.ts_iso[:16]}Z {ev_n.category} ({ev_n.label})"

    mins_since_prev: float | None = None
    prev_label: str | None = None
    if idx_prev >= 0:
        ev_p = SCHEDULED_MACRO_EVENTS[idx_prev]
        mins_since_prev = (ts_sec - ev_p.ts_sec) / 60.0
        prev_label = f"{ev_p.ts_iso[:16]}Z {ev_p.category} ({ev_p.label})"

    active: str | None = None
    if mins_since_prev is not None and 0.0 <= mins_since_prev <= post_mins:
        active = prev_label
    elif mins_to_next is not None and 0.0 <= mins_to_next <= pre_mins:
        active = next_label

    in_win = active is not None
    return MacroEventStatus(
        in_shock_window=in_win,
        macro_mult=float(shock_mult) if in_win else 1.0,
        active_event=active,
        next_event=next_label,
        mins_to_next=round(mins_to_next, 1) if mins_to_next is not None else None,
        mins_since_prev=round(mins_since_prev, 1) if mins_since_prev is not None else None,
    )


def is_macro_shock_window_vec(
    ts_sec: np.ndarray,
    *,
    pre_mins: float = DEFAULT_MACRO_PRE_MINS,
    post_mins: float = DEFAULT_MACRO_POST_MINS,
) -> np.ndarray:
    """Vectorized causal check for [-pre_mins, +post_mins] around scheduled macro releases."""
    arr = np.asarray(ts_sec, dtype=np.int64)
    if len(arr) == 0:
        return np.zeros(0, dtype=bool)
    pos_prev = np.searchsorted(_SCHEDULED_TS_ARR, arr, side="right") - 1
    m_since = np.full(len(arr), 1e9, dtype=float)
    valid_prev = pos_prev >= 0
    m_since[valid_prev] = (arr[valid_prev] - _SCHEDULED_TS_ARR[pos_prev[valid_prev]]) / 60.0

    pos_next = np.searchsorted(_SCHEDULED_TS_ARR, arr, side="left")
    m_to = np.full(len(arr), 1e9, dtype=float)
    valid_next = pos_next < len(_SCHEDULED_TS_ARR)
    m_to[valid_next] = (_SCHEDULED_TS_ARR[pos_next[valid_next]] - arr[valid_next]) / 60.0

    return ((m_since >= 0.0) & (m_since <= post_mins)) | ((m_to >= 0.0) & (m_to <= pre_mins))


def damp_alpha_tilt(
    tilt: float,
    vol_shock_1h_7d: float,
    *,
    shock_15m_7d: float = 0.0,
    in_macro_window: bool = False,
    tau: float = DEFAULT_VOL_SHOCK_TAU,
    gamma: float = DEFAULT_VOL_SHOCK_GAMMA,
    jump_tau: float = DEFAULT_JUMP_15M_TAU,
    jump_gamma: float = DEFAULT_JUMP_15M_GAMMA,
    macro_mult: float = DEFAULT_MACRO_SHOCK_MULT,
) -> float:
    """Bayesian temperature attenuation of logit tilt during exogenous vol/jump/macro shocks."""
    ex_vol = max(0.0, float(vol_shock_1h_7d) - float(tau))
    ex_jmp = max(0.0, float(shock_15m_7d) - float(jump_tau))
    denom = (1.0 + float(gamma) * ex_vol) * (1.0 + float(jump_gamma) * ex_jmp)
    damped = float(tilt) / denom
    if in_macro_window:
        damped *= float(macro_mult)
    return float(min(max(damped, -4.0), 4.0))


def damp_alpha_tilt_vec(
    tilts: np.ndarray,
    vol_shock_1h_7d: np.ndarray,
    *,
    shock_15m_7d: np.ndarray | None = None,
    in_macro_window: np.ndarray | None = None,
    tau: float = DEFAULT_VOL_SHOCK_TAU,
    gamma: float = DEFAULT_VOL_SHOCK_GAMMA,
    jump_tau: float = DEFAULT_JUMP_15M_TAU,
    jump_gamma: float = DEFAULT_JUMP_15M_GAMMA,
    macro_mult: float = DEFAULT_MACRO_SHOCK_MULT,
) -> np.ndarray:
    """Vectorized Bayesian temperature attenuation matching ``damp_alpha_tilt``."""
    ex_vol = np.maximum(0.0, np.asarray(vol_shock_1h_7d, dtype=float) - float(tau))
    denom = 1.0 + float(gamma) * ex_vol
    if shock_15m_7d is not None and float(jump_gamma) > 0.0:
        ex_jmp = np.maximum(0.0, np.asarray(shock_15m_7d, dtype=float) - float(jump_tau))
        denom = denom * (1.0 + float(jump_gamma) * ex_jmp)
    out = np.asarray(tilts, dtype=float) / denom
    if in_macro_window is not None:
        out = np.where(np.asarray(in_macro_window, dtype=bool), out * float(macro_mult), out)
    return np.clip(out, -4.0, 4.0)
