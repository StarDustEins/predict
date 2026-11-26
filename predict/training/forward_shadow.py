"""Forward candidate, execution-counterfactual, and EV-threshold analytics."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from typing import Any

import pandas as pd

from ..strategies.preopen_alpha.execution import DepthLevel, all_in_unit_cost, walk_ask_depth

EV_THRESHOLDS = (0.02, 0.03, 0.04, 0.05, 0.06)


def _json_text(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _number(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _levels(raw: Any) -> list[DepthLevel]:
    if not isinstance(raw, list):
        return []
    out: list[DepthLevel] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            price, size = _number(item[0]), _number(item[1])
            if 0.0 < price < 1.0 and size > 0.0:
                out.append(DepthLevel(price=price, size=size))
    return out


def _win_rate_ci95(wins: int, count: int) -> list[float] | None:
    if count <= 0:
        return None
    z = 1.959963984540054
    p = wins / count
    denom = 1.0 + z * z / count
    center = (p + z * z / (2 * count)) / denom
    margin = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denom
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def _trade_stats(frame: pd.DataFrame, pnl_column: str = "hypo_pnl_usdc") -> dict[str, Any]:
    settled = frame[frame[pnl_column].notna()] if pnl_column in frame else frame.iloc[0:0]
    wins = int((settled["won"] == 1).sum()) if "won" in settled else 0
    count = len(settled)
    stake = float(settled["stake_usdc"].fillna(0.0).sum()) if count else 0.0
    pnl = float(settled[pnl_column].sum()) if count else 0.0
    curve = settled[pnl_column].astype(float).cumsum() if count else pd.Series(dtype=float)
    drawdown = float((curve - curve.cummax()).min()) if count else 0.0
    return {
        "settled": count,
        "wins": wins,
        "losses": count - wins,
        "win_rate": round(wins / count, 4) if count else None,
        "win_rate_ci95": _win_rate_ci95(wins, count),
        "hypo_stake_usdc": round(stake, 4),
        "hypo_pnl_usdc": round(pnl, 4),
        "hypo_roi": round(pnl / stake, 4) if stake > 0 else None,
        "max_drawdown_usdc": round(min(0.0, drawdown), 4),
    }


def _execution_class(record: dict[str, Any]) -> str:
    execution = record.get("live_execution")
    if isinstance(execution, dict):
        status = str(execution.get("status") or "unknown")
        if status in ("insufficient_balance", "insufficient_allowance"):
            return "insufficient_balance"
        if execution.get("executed"):
            return "filled"
        if status == "fak_no_fill":
            return "fak_no_fill"
        return status
    reason = str(record.get("shadow_reason") or "")
    if "余额" in reason or "净值" in reason:
        return "insufficient_balance"
    if reason:
        return "shadow_blocked"
    return "not_attempted"


def _settlement(record: dict[str, Any], up_won: Any) -> tuple[int | None, float | None]:
    if up_won is None or pd.isna(up_won):
        return None, None
    side = str(record.get("side") or "")
    shares = _number(record.get("shares"))
    price = _number(record.get("avg_fill_price") or record.get("ask_price"))
    if side not in ("YES", "NO") or shares <= 0.0 or price <= 0.0:
        return None, None
    won = int((side == "YES") == bool(int(up_won)))
    cost = shares * all_in_unit_cost(price, _number(record.get("fee_rate"), 0.01))
    return won, round(shares - cost if won else -cost, 4)


def _counterfactual_fill(
    record: dict[str, Any],
    levels: list[DepthLevel],
    tick_buffer: float,
) -> Any:
    payload = record.get("payload") or {}
    stake = _number(record.get("stake_usdc"))
    return walk_ask_depth(
        levels,
        target_usdc=stake,
        min_shares=_number(payload.get("min_shares"), 5.0),
        available_cash=max(stake * 2.5, 25.0),
        p_lead=_number(record.get("p_side_model")),
        fee_rate=_number(record.get("fee_rate"), 0.01),
        min_ev=0.0,
        max_ask=_number(payload.get("max_ask"), 0.66),
        tick_buffer=tick_buffer,
    )


def _attach_counterfactuals(record: dict[str, Any], markout_1s: dict[str, Any]) -> None:
    if record.get("stage") != "final":
        return
    payload = record.get("payload") or {}
    depth_key = "up_asks_top5" if record.get("side") == "YES" else "down_asks_top5"
    fills = {
        "tick_001": _counterfactual_fill(record, _levels(payload.get(depth_key)), 0.01),
        "tick_002": _counterfactual_fill(record, _levels(payload.get(depth_key)), 0.02),
    }
    for name, fill in fills.items():
        record[f"nominal_fill_{name}"] = fill is not None
        record[f"nominal_avg_price_{name}"] = fill.avg_price if fill is not None else None
        record[f"stake_usdc_{name}"] = fill.amount_usdc if fill is not None else None
        if fill is None:
            record[f"hypo_pnl_usdc_{name}"] = None
        else:
            variant_record = {
                **record,
                "shares": fill.shares,
                "avg_fill_price": fill.avg_price,
            }
            _, record[f"hypo_pnl_usdc_{name}"] = _settlement(
                variant_record, record.get("up_won")
            )
    requote = _counterfactual_fill(record, _levels(markout_1s.get("asks_top5")), 0.02)
    combined = fills["tick_002"] or requote
    record["nominal_fill_requote_1s"] = combined is not None
    record["requote_1s_attempted"] = fills["tick_002"] is None and bool(markout_1s)
    record["requote_1s_nominal_fill"] = requote is not None
    record["stake_usdc_requote_1s"] = combined.amount_usdc if combined is not None else None
    if combined is None:
        record["hypo_pnl_usdc_requote_1s"] = None
    else:
        _, record["hypo_pnl_usdc_requote_1s"] = _settlement(
            {**record, "shares": combined.shares, "avg_fill_price": combined.avg_price},
            record.get("up_won"),
        )


def build_forward_candidate_frame(
    candidates: Iterable[dict[str, Any]],
    markouts: Iterable[dict[str, Any]],
    outcomes: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join candidate scans to final outcomes and compute explicitly nominal Shadow variants."""
    markout_map: dict[tuple[str, int], dict[str, Any]] = {}
    for item in markouts:
        try:
            key = (str(item["slug"]), int(item["horizon_secs"]))
        except (KeyError, TypeError, ValueError):
            continue
        markout_map[key] = item

    enriched: list[dict[str, Any]] = []
    for original in candidates:
        if original.get("side") not in ("YES", "NO"):
            continue
        record = dict(original)
        slug = str(record.get("slug") or "")
        won, pnl = _settlement(record, outcomes.get(slug))
        record["up_won"] = outcomes.get(slug)
        record["won"] = won
        record["hypo_pnl_usdc"] = pnl
        record["execution_class"] = _execution_class(record)
        for horizon in (1, 5):
            mark = markout_map.get((slug, horizon), {})
            record[f"markout_{horizon}s_px"] = mark.get("side_mid_markout_px")
            record[f"markout_{horizon}s_status"] = mark.get("status")
        _attach_counterfactuals(record, markout_map.get((slug, 1), {}))
        enriched.append(record)

    if not enriched:
        return pd.DataFrame(), {"candidate_scans": 0, "final_candidates": 0}
    frame = pd.DataFrame(enriched)
    finals = frame[frame["stage"].eq("final")].copy()
    finals = finals.sort_values("recorded_at").drop_duplicates("slug", keep="last")
    summary: dict[str, Any] = {
        "candidate_scans": int(len(frame)),
        "final_candidates": int(len(finals)),
        "settled_final_candidates": int(finals["won"].notna().sum()),
        "assumptions": [
            "所有 Shadow PnL 均按记录时可见盘口名义成交计算，不代表真实 CLOB 可成交。",
            "tick .01/.02 对照使用同一五档盘口与费用公式；重报对照使用 +1s 公共盘口快照。",
            "余额不足样本从执行对照剔除，但保留在独立候选生命周期数据中。",
            "EV 阈值仅作前向 Shadow 统计，不自动修改线上参数。",
        ],
        "actual_execution": {
            "attempts": int(finals["live_execution"].notna().sum()),
            "fills": int(finals["execution_class"].eq("filled").sum()),
            "fak_no_fill": int(finals["execution_class"].eq("fak_no_fill").sum()),
            "insufficient_balance": int(
                finals["execution_class"].eq("insufficient_balance").sum()
            ),
        },
        "ev_thresholds": {},
        "execution_variants": {},
        "by_symbol": {},
    }
    for threshold in EV_THRESHOLDS:
        selected = finals[finals["expected_ev"].astype(float) >= threshold]
        summary["ev_thresholds"][f"{threshold:.2f}"] = _trade_stats(selected)

    eligible = finals[~finals["execution_class"].eq("insufficient_balance")].copy()
    for variant in ("tick_001", "tick_002", "requote_1s"):
        selected = eligible[eligible[f"nominal_fill_{variant}"].eq(True)].copy()
        selected["stake_usdc"] = selected[f"stake_usdc_{variant}"]
        selected["hypo_pnl_usdc"] = selected[f"hypo_pnl_usdc_{variant}"]
        stats = _trade_stats(selected)
        stats["eligible_candidates"] = int(len(eligible))
        stats["nominal_fills"] = int(len(selected))
        stats["nominal_fill_rate"] = (
            round(len(selected) / len(eligible), 4) if len(eligible) else None
        )
        stats["mean_markout_5s_px"] = (
            round(float(selected["markout_5s_px"].dropna().mean()), 6)
            if selected["markout_5s_px"].notna().any()
            else None
        )
        summary["execution_variants"][variant] = stats

    for symbol, group in finals.groupby("symbol"):
        summary["by_symbol"][str(symbol)] = _trade_stats(group)

    for column in ("payload", "live_execution"):
        if column in frame:
            frame[column] = frame[column].map(_json_text)
    return frame, summary
