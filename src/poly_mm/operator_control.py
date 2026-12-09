"""Shared pause / resume / demote / promote / quota control for one SQLite risk row.

The web API only writes ``strategy_risk_state``. The trading process applies
pause and resume from that row inside the existing portfolio rebalance. Telegram
calls the same write, then applies the same in-process transition immediately.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from poly_mm.risk_allocator import BetSizeMode, PersistedRiskState, RiskTier
from poly_mm.storage import TradeStore
from poly_mm.telegram import format_operator_control_card

_OPERATOR_PAUSE_REASON = "operator_pause"


@dataclass(frozen=True, slots=True)
class OperatorControlResult:
    """Outcome of one operator control write."""

    ok: bool
    strategy_id: str
    action: str
    new_tier: str
    paused: bool
    changed: bool
    rejected: bool
    demoted: bool
    message: str
    reason: str = ""
    allocated_budget_pct: float | None = None


def describe_pause(strategy_id: str, *, changed: bool) -> str:
    """Human-readable pause result. Idempotent repeats say the state is unchanged."""
    if not changed:
        return (
            f"{strategy_id} 已处于暂停，没有重复变更。"
            "已停止新的实盘建仓，已有持仓出场继续。"
        )
    return f"已暂停 {strategy_id}。已停止新的实盘建仓，已有持仓出场继续。"


def describe_resume(strategy_id: str, *, changed: bool, demoted: bool) -> str:
    """Human-readable resume result. Demoted slots do not start live builds again."""
    if not changed:
        return f"{strategy_id} 没有处于暂停，无需恢复。"
    if demoted:
        return (
            f"已清除 {strategy_id} 的暂停标记。"
            "策略仍是降级纸盘，不会恢复实盘建仓。"
        )
    return f"已恢复 {strategy_id}。未降级，已清除暂停，可以重新开仓。"


def describe_demote(strategy_id: str) -> str:
    """Human-readable demote result."""
    return f"已把 {strategy_id} 降为纸盘。已停止新的实盘建仓，已有持仓出场继续。"


def describe_promote(strategy_id: str, *, min_pct: float) -> str:
    """Human-readable probation promote result."""
    return f"已把 {strategy_id} 升为观察仓（SMALL_LOSS，试用仓 {min_pct:.0%}）。"


def describe_paper_promote(strategy_id: str) -> str:
    """Refusal copy for a manifest ``mode=paper`` slot."""
    return f"{strategy_id} 在清单里是纸盘（mode=paper），不能升成实盘。"


def _now_utc() -> str:
    return datetime.now(UTC).isoformat()


def _connect_rw(db_path: str | Path) -> sqlite3.Connection:
    TradeStore.ensure_risk_tables(db_path)
    return sqlite3.connect(Path(db_path), timeout=5.0)


def _is_blocked_tier(tier: str | None, manual_override: str | None) -> bool:
    """True when resume must not clear drain into new live builds."""
    upper = (tier or "").upper()
    return upper in {"DEMOTED_PAPER", "ELIMINATED"} or manual_override == "FORCE_PAPER"


def _public_tier(state: Any | None, *, paused: bool) -> str:
    if state is None or getattr(state, "control_only", False):
        return "PAUSED" if paused else "RUNNING"
    tier = state.tier
    return str(tier.value if hasattr(tier, "value") else tier)


def persist_pause(
    db_path: str | Path,
    strategy_id: str,
    *,
    reason: str = _OPERATOR_PAUSE_REASON,
) -> OperatorControlResult:
    """Set ``paused`` on the strategy's risk row without changing its tier."""
    now_utc = _now_utc()
    eff_reason = (reason or "").strip() or _OPERATOR_PAUSE_REASON
    prev_map = (
        TradeStore.query_strategy_risk_states(db_path) if Path(db_path).exists() else {}
    )
    prev = prev_map.get(strategy_id)
    already = bool(prev is not None and prev.paused)
    conn = _connect_rw(db_path)
    try:
        conn.execute(
            """
            INSERT INTO strategy_risk_state (
                strategy_id, tier, allocated_budget_pct, bet_size_mode, risk_scale,
                reason, updated_at_utc, demoted_at_utc, evaluation_epoch_utc,
                manual_override, paused, control_only
            ) VALUES (?, 'WARMUP', 0, 'PERCENTAGE', 1, ?, ?, NULL, NULL, NULL, 1, 1)
            ON CONFLICT(strategy_id) DO UPDATE SET
                paused = 1,
                updated_at_utc = excluded.updated_at_utc
            """,
            (strategy_id, f"operator_pause_hold:{eff_reason}", now_utc),
        )
        conn.commit()
    finally:
        conn.close()
    stored = TradeStore.query_strategy_risk_states(db_path).get(strategy_id)
    paused = True
    demoted = _is_blocked_tier(
        None if stored is None or stored.control_only else stored.tier.value,
        None if stored is None or stored.control_only else stored.manual_override,
    )
    return OperatorControlResult(
        ok=True,
        strategy_id=strategy_id,
        action="pause",
        new_tier=_public_tier(stored, paused=paused),
        paused=paused,
        changed=not already,
        rejected=False,
        demoted=demoted,
        message=describe_pause(strategy_id, changed=not already),
        reason=eff_reason,
    )


def persist_resume(
    db_path: str | Path,
    strategy_id: str,
    *,
    reason: str = "operator_resume",
) -> OperatorControlResult:
    """Clear ``paused`` on the same risk row. Does not change tier or FORCE_PAPER."""
    _ = reason
    now_utc = _now_utc()
    prev_map = (
        TradeStore.query_strategy_risk_states(db_path) if Path(db_path).exists() else {}
    )
    prev = prev_map.get(strategy_id)
    if prev is None or not prev.paused:
        return OperatorControlResult(
            ok=True,
            strategy_id=strategy_id,
            action="resume",
            new_tier=_public_tier(prev, paused=False),
            paused=False,
            changed=False,
            rejected=False,
            demoted=_is_blocked_tier(
                None if prev is None or prev.control_only else prev.tier.value,
                None if prev is None or prev.control_only else prev.manual_override,
            ),
            message=describe_resume(strategy_id, changed=False, demoted=False),
            reason="operator_resume",
        )
    demoted = _is_blocked_tier(
        None if prev.control_only else prev.tier.value,
        None if prev.control_only else prev.manual_override,
    )
    conn = _connect_rw(db_path)
    try:
        conn.execute(
            """
            UPDATE strategy_risk_state
            SET paused = 0, updated_at_utc = ?
            WHERE strategy_id = ?
            """,
            (now_utc, strategy_id),
        )
        conn.execute(
            """
            DELETE FROM strategy_risk_state
            WHERE strategy_id = ? AND control_only = 1 AND paused = 0
            """,
            (strategy_id,),
        )
        conn.commit()
    finally:
        conn.close()
    stored = TradeStore.query_strategy_risk_states(db_path).get(strategy_id)
    return OperatorControlResult(
        ok=True,
        strategy_id=strategy_id,
        action="resume",
        new_tier=_public_tier(stored, paused=False),
        paused=False,
        changed=True,
        rejected=False,
        demoted=demoted,
        message=describe_resume(strategy_id, changed=True, demoted=demoted),
        reason="operator_resume",
    )


def persist_demote(
    db_path: str | Path,
    strategy_id: str,
    *,
    reason: str,
    wallet_equity_usdc: float | None = None,
) -> OperatorControlResult:
    """Write DEMOTED_PAPER + FORCE_PAPER on the shared risk row."""
    now_utc = _now_utc()
    eff_reason = (reason or "").strip() or "manual_demote_to_paper"
    prev_map = (
        TradeStore.query_strategy_risk_states(db_path) if Path(db_path).exists() else {}
    )
    prev = prev_map.get(strategy_id)
    real_prev = prev if prev is not None and not prev.control_only else None
    TradeStore.upsert_strategy_risk_state(
        db_path,
        PersistedRiskState(
            strategy_id=strategy_id,
            tier=RiskTier.DEMOTED_PAPER,
            allocated_budget_pct=0.0,
            bet_size_mode=BetSizeMode.PAPER_ONLY,
            risk_scale=0.0,
            reason=eff_reason,
            updated_at_utc=now_utc,
            demoted_at_utc=now_utc,
            evaluation_epoch_utc=real_prev.evaluation_epoch_utc if real_prev else None,
            manual_override="FORCE_PAPER",
            paused=bool(prev.paused) if prev is not None else False,
        ),
    )
    TradeStore.record_risk_tier_event(
        db_path,
        strategy_id=strategy_id,
        prev_tier=real_prev.tier.value if real_prev else None,
        new_tier=RiskTier.DEMOTED_PAPER.value,
        allocated_budget_pct=0.0,
        bet_size_mode=BetSizeMode.PAPER_ONLY.value,
        reason=eff_reason,
        wallet_equity_usdc=wallet_equity_usdc,
    )
    stored = TradeStore.query_strategy_risk_states(db_path).get(strategy_id)
    return OperatorControlResult(
        ok=True,
        strategy_id=strategy_id,
        action="demote",
        new_tier=RiskTier.DEMOTED_PAPER.value,
        paused=bool(stored.paused) if stored is not None else False,
        changed=real_prev is None or real_prev.tier != RiskTier.DEMOTED_PAPER,
        rejected=False,
        demoted=True,
        message=describe_demote(strategy_id),
        reason=eff_reason,
        allocated_budget_pct=0.0,
    )


def persist_promote(
    db_path: str | Path,
    strategy_id: str,
    *,
    reason: str,
    manifest_mode: str,
    small_loss_min_pct: float,
    wallet_equity_usdc: float | None = None,
) -> OperatorControlResult:
    """Write a SMALL_LOSS probation row, or refuse a manifest paper slot."""
    if str(manifest_mode).strip().lower() == "paper":
        prev_map = (
            TradeStore.query_strategy_risk_states(db_path) if Path(db_path).exists() else {}
        )
        prev = prev_map.get(strategy_id)
        return OperatorControlResult(
            ok=False,
            strategy_id=strategy_id,
            action="promote",
            new_tier="PAPER",
            paused=bool(prev.paused) if prev is not None else False,
            changed=False,
            rejected=True,
            demoted=False,
            message=describe_paper_promote(strategy_id),
            reason="shadow_paper_isolated",
        )

    now_utc = _now_utc()
    eff_reason = (reason or "").strip() or "manual_promote_probation"
    min_pct = max(0.0, min(1.0, float(small_loss_min_pct)))
    prev_map = (
        TradeStore.query_strategy_risk_states(db_path) if Path(db_path).exists() else {}
    )
    prev = prev_map.get(strategy_id)
    real_prev = prev if prev is not None and not prev.control_only else None
    TradeStore.upsert_strategy_risk_state(
        db_path,
        PersistedRiskState(
            strategy_id=strategy_id,
            tier=RiskTier.SMALL_LOSS,
            allocated_budget_pct=min_pct,
            bet_size_mode=BetSizeMode.MIN_FLOOR,
            risk_scale=0.5,
            reason=eff_reason,
            updated_at_utc=now_utc,
            demoted_at_utc=None,
            evaluation_epoch_utc=now_utc,
            manual_override="PROBATION",
            paused=bool(prev.paused) if prev is not None else False,
        ),
    )
    # SMALL_LOSS is not a demotion, so the upsert keeps an old pin. Probation
    # must start from the allocator floor, not the previous operator quota.
    conn = _connect_rw(db_path)
    try:
        conn.execute(
            "UPDATE strategy_risk_state SET operator_quota_pct = NULL WHERE strategy_id = ?",
            (strategy_id,),
        )
        conn.commit()
    finally:
        conn.close()
    TradeStore.record_risk_tier_event(
        db_path,
        strategy_id=strategy_id,
        prev_tier=real_prev.tier.value if real_prev else None,
        new_tier=RiskTier.SMALL_LOSS.value,
        allocated_budget_pct=min_pct,
        bet_size_mode=BetSizeMode.MIN_FLOOR.value,
        reason=eff_reason,
        wallet_equity_usdc=wallet_equity_usdc,
    )
    stored = TradeStore.query_strategy_risk_states(db_path).get(strategy_id)
    return OperatorControlResult(
        ok=True,
        strategy_id=strategy_id,
        action="promote",
        new_tier=RiskTier.SMALL_LOSS.value,
        paused=bool(stored.paused) if stored is not None else False,
        changed=True,
        rejected=False,
        demoted=False,
        message=describe_promote(strategy_id, min_pct=min_pct),
        reason=eff_reason,
        allocated_budget_pct=min_pct,
    )


_CLEAR_TOKENS = frozenset({"clear", "auto", "off", "自动"})


def _pct_label(pct: float) -> str:
    points = pct * 100.0
    if abs(points - round(points)) < 1e-6:
        return f"{points:.0f}%"
    return f"{points:.1f}%"


def parse_quota_spec(token: str) -> tuple[str, float | None]:
    """Parse a Telegram quota token.

    Values above 1 are percent points (``12`` → 0.12). Values at or below 1 are
    fractions (``0.12`` → 0.12). ``clear`` / ``auto`` / ``自动`` / ``off`` clears.
    """
    text = (token or "").strip()
    if not text:
        return "invalid", None
    if text.lower() in _CLEAR_TOKENS or text in _CLEAR_TOKENS:
        return "clear", None
    try:
        value = float(text)
    except ValueError:
        return "invalid", None
    if value != value or value in {float("inf"), float("-inf")}:
        return "invalid", None
    if value > 1.0:
        value = value / 100.0
    return "set", value


def quota_fraction_from_human_percent(value: float) -> float | None:
    """Convert an API percent (``16`` means 16%) into a fraction."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in {float("inf"), float("-inf")}:
        return None
    return number / 100.0


def describe_quota_set(strategy_id: str, pct: float, *, changed: bool) -> str:
    label = _pct_label(pct)
    if not changed:
        return f"{strategy_id} 的配额已经是 {label}，没有重复变更。"
    return f"已把 {strategy_id} 的配额固定为 {label}。下一次配额重算会按这个比例分配。"


def describe_quota_clear(strategy_id: str, *, changed: bool) -> str:
    if not changed:
        return f"{strategy_id} 没有固定配额，下一次配额重算仍按自动分配。"
    return f"已取消 {strategy_id} 的固定配额。下一次配额重算会恢复自动分配。"


def describe_quota_paper(strategy_id: str) -> str:
    return f"{strategy_id} 是纸盘策略，没有实盘配额。"


def describe_quota_demoted(strategy_id: str) -> str:
    return f"{strategy_id} 已降为纸盘，配额保持 0%，升回观察仓之后才能设定。"


def describe_quota_eliminated(strategy_id: str) -> str:
    return f"{strategy_id} 已淘汰，配额保持 0%。"


def describe_quota_range(pct: float, *, max_strategy_pct: float, max_deployable_pct: float) -> str:
    return (
        f"配额 {_pct_label(pct)} 超出范围。"
        f"必须大于 0 且不超过单策略上限 {_pct_label(max_strategy_pct)}"
        f"（可部署上限 {_pct_label(max_deployable_pct)}）。"
    )


def describe_quota_sum(
    pct: float,
    *,
    total_pct: float,
    max_deployable_pct: float,
    cash_reserve_pct: float,
) -> str:
    return (
        f"设定 {_pct_label(pct)} 后，实盘配额合计 {_pct_label(total_pct)}，"
        f"超过可部署上限 {_pct_label(max_deployable_pct)}"
        f"（现金储备 {_pct_label(cash_reserve_pct)}）。"
    )


def _manifest_budget(slot: Any) -> float | None:
    for owner in (getattr(slot, "spec", None), getattr(slot, "slot", None), slot):
        if owner is None:
            continue
        raw = getattr(owner, "allocated_budget_pct", None)
        if raw is None:
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return None


def _real_tier_value(state: Any | None) -> str:
    if state is None or getattr(state, "control_only", False):
        return ""
    tier = state.tier
    return str(tier.value if hasattr(tier, "value") else tier).upper()


def _peer_live_pct(slot: Any, state: Any | None) -> float:
    if _slot_manifest_mode(slot) == "paper":
        return 0.0
    if state is not None and not getattr(state, "control_only", False):
        tier_value = _real_tier_value(state)
        if tier_value in {"DEMOTED_PAPER", "ELIMINATED"} or getattr(
            state, "manual_override", None
        ) == "FORCE_PAPER":
            return 0.0
        return max(0.0, float(state.allocated_budget_pct))
    budget = _manifest_budget(slot)
    if budget is None or budget <= 0.0:
        return 0.0
    return budget


def other_live_allocated_pct(
    strategy_id: str,
    slots: Sequence[Any],
    states: dict[str, Any],
) -> float:
    """Sum other live books. Paper, demoted, and eliminated rows do not count."""
    total = 0.0
    for slot in slots:
        sid = str(getattr(slot, "strategy_id", "") or "")
        if not sid or sid == strategy_id:
            continue
        total += _peer_live_pct(slot, states.get(sid))
    return total


def resolve_quota(
    *,
    strategy_id: str,
    slots: Sequence[Any],
    states: dict[str, Any],
    manifest_mode: str,
    quota_fraction: float | None,
    clear: bool,
    max_strategy_pct: float,
    cash_reserve_pct: float,
) -> OperatorControlResult:
    """Decide a quota write without touching SQLite."""
    prev = states.get(strategy_id)
    paused = bool(getattr(prev, "paused", False)) if prev is not None else False
    tier_value = _real_tier_value(prev) or _public_tier(prev, paused=paused)
    max_deployable = max(0.0, min(1.0, 1.0 - float(cash_reserve_pct)))
    cap = min(float(max_strategy_pct), max_deployable)

    def _result(
        *,
        ok: bool,
        changed: bool,
        rejected: bool,
        message: str,
        reason: str,
        allocated: float | None,
        new_tier: str | None = None,
        demoted: bool = False,
    ) -> OperatorControlResult:
        return OperatorControlResult(
            ok=ok,
            strategy_id=strategy_id,
            action="quota",
            new_tier=new_tier if new_tier is not None else tier_value,
            paused=paused,
            changed=changed,
            rejected=rejected,
            demoted=demoted,
            message=message,
            reason=reason,
            allocated_budget_pct=allocated,
        )

    if str(manifest_mode).strip().lower() == "paper":
        return _result(
            ok=False,
            changed=False,
            rejected=True,
            message=describe_quota_paper(strategy_id),
            reason="shadow_paper_isolated",
            allocated=None,
            new_tier="PAPER",
        )

    stored_pin = getattr(prev, "operator_quota_pct", None) if prev is not None else None
    if clear:
        changed = stored_pin is not None
        return _result(
            ok=True,
            changed=changed,
            rejected=False,
            message=describe_quota_clear(strategy_id, changed=changed),
            reason="operator_quota_clear",
            allocated=None,
        )

    real_tier = _real_tier_value(prev)
    force_paper = (
        prev is not None
        and not getattr(prev, "control_only", False)
        and getattr(prev, "manual_override", None) == "FORCE_PAPER"
    )
    if force_paper or real_tier == "DEMOTED_PAPER":
        return _result(
            ok=False,
            changed=False,
            rejected=True,
            message=describe_quota_demoted(strategy_id),
            reason="demoted_paper",
            allocated=None,
            new_tier="DEMOTED_PAPER",
            demoted=True,
        )
    if real_tier == "ELIMINATED":
        return _result(
            ok=False,
            changed=False,
            rejected=True,
            message=describe_quota_eliminated(strategy_id),
            reason="eliminated",
            allocated=None,
            new_tier="ELIMINATED",
        )

    pct = 0.0 if quota_fraction is None else float(quota_fraction)
    if not (0.0 < pct <= cap + 1e-12):
        return _result(
            ok=False,
            changed=False,
            rejected=True,
            message=describe_quota_range(
                pct,
                max_strategy_pct=cap,
                max_deployable_pct=max_deployable,
            ),
            reason="quota_out_of_range",
            allocated=None,
        )
    others = other_live_allocated_pct(strategy_id, slots, states)
    total = pct + others
    if total > max_deployable + 1e-9:
        return _result(
            ok=False,
            changed=False,
            rejected=True,
            message=describe_quota_sum(
                pct,
                total_pct=total,
                max_deployable_pct=max_deployable,
                cash_reserve_pct=float(cash_reserve_pct),
            ),
            reason="quota_exceeds_deployable",
            allocated=None,
        )
    changed = stored_pin is None or abs(float(stored_pin) - pct) > 1e-6
    return _result(
        ok=True,
        changed=changed,
        rejected=False,
        message=describe_quota_set(strategy_id, pct, changed=changed),
        reason="operator_quota",
        allocated=pct,
    )


def _write_operator_quota(
    db_path: str | Path,
    strategy_id: str,
    *,
    quota_pct: float | None,
    reason: str,
) -> None:
    """Write or clear the pin without changing tier, pause, or manual override.

    A brand-new row stays ``control_only`` so the pin does not freeze WARMUP.
    The next rebalance upsert turns it into a real tier and keeps the pin.
    """
    now_utc = _now_utc()
    conn = _connect_rw(db_path)
    try:
        if quota_pct is None:
            conn.execute(
                """
                UPDATE strategy_risk_state
                SET operator_quota_pct = NULL, updated_at_utc = ?
                WHERE strategy_id = ?
                """,
                (now_utc, strategy_id),
            )
            conn.execute(
                """
                DELETE FROM strategy_risk_state
                WHERE strategy_id = ?
                  AND control_only = 1
                  AND paused = 0
                  AND operator_quota_pct IS NULL
                """,
                (strategy_id,),
            )
        else:
            conn.execute(
                """
                INSERT INTO strategy_risk_state (
                    strategy_id, tier, allocated_budget_pct, bet_size_mode, risk_scale,
                    reason, updated_at_utc, demoted_at_utc, evaluation_epoch_utc,
                    manual_override, paused, control_only, operator_quota_pct
                ) VALUES (?, 'WARMUP', 0, 'PERCENTAGE', 1, ?, ?, NULL, NULL, NULL, 0, 1, ?)
                ON CONFLICT(strategy_id) DO UPDATE SET
                    operator_quota_pct = excluded.operator_quota_pct,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (strategy_id, reason or "operator_quota", now_utc, float(quota_pct)),
            )
        conn.commit()
    finally:
        conn.close()


def persist_quota(
    db_path: str | Path,
    strategy_id: str,
    *,
    slots: Sequence[Any],
    manifest_mode: str,
    quota_fraction: float | None,
    clear: bool,
    max_strategy_pct: float,
    cash_reserve_pct: float,
) -> OperatorControlResult:
    """Validate and store an operator quota pin on the shared risk row."""
    states = (
        TradeStore.query_strategy_risk_states(db_path) if Path(db_path).exists() else {}
    )
    result = resolve_quota(
        strategy_id=strategy_id,
        slots=slots,
        states=states,
        manifest_mode=manifest_mode,
        quota_fraction=quota_fraction,
        clear=clear,
        max_strategy_pct=max_strategy_pct,
        cash_reserve_pct=cash_reserve_pct,
    )
    if result.ok and result.changed:
        written = None if result.reason == "operator_quota_clear" else result.allocated_budget_pct
        _write_operator_quota(
            db_path,
            strategy_id,
            quota_pct=written,
            reason=result.reason,
        )
    return result


def apply_operator_quota(strategy: Any, quota_pct: float | None) -> None:
    """Set the in-process budget share without changing the risk tier."""
    try:
        strategy._dynamic_budget_pct_override = quota_pct
    except Exception:
        return


def apply_operator_pause(strategy: Any, *, reason: str = _OPERATOR_PAUSE_REASON) -> None:
    """Enter drain: block new BUILD orders and keep exits running."""
    enter = getattr(strategy, "enter_drain_mode", None)
    if enter is not None:
        enter(reason=reason)
        return
    set_draining = getattr(strategy, "set_draining", None)
    if set_draining is not None:
        set_draining(True)
    if hasattr(strategy, "_drain_reason"):
        strategy._drain_reason = reason


def apply_operator_resume(
    strategy: Any,
    *,
    demoted: bool,
    global_drain: bool = False,
) -> None:
    """Clear an operator pause drain when the strategy is not demoted or eliminated."""
    if demoted or global_drain:
        return
    if str(getattr(strategy, "_drain_reason", "") or "") != _OPERATOR_PAUSE_REASON:
        return
    set_draining = getattr(strategy, "set_draining", None)
    if set_draining is not None:
        set_draining(False)
    if hasattr(strategy, "_drain_reason"):
        strategy._drain_reason = ""


def _strategy_blocks_resume(slot: Any, strategy: Any, state: Any | None) -> bool:
    if getattr(slot, "demoted_from_live", False):
        return True
    if getattr(strategy, "is_demoted_to_paper", False):
        return True
    tier = str(getattr(strategy, "risk_tier", "") or "").upper()
    if tier == "ELIMINATED":
        return True
    if state is None or getattr(state, "control_only", False):
        return False
    override = getattr(state, "manual_override", None)
    state_tier = state.tier
    tier_value = str(state_tier.value if hasattr(state_tier, "value") else state_tier)
    return _is_blocked_tier(tier_value, override)


def apply_persisted_pause_state(
    slots: Sequence[Any],
    states: dict[str, Any],
    *,
    global_drain: bool,
    paused_memory: dict[str, bool],
) -> None:
    """Apply persisted pause/resume flags onto in-memory strategy objects."""
    for slot in slots:
        sid = str(slot.strategy_id)
        state = states.get(sid)
        paused = bool(getattr(state, "paused", False)) if state is not None else False
        paused_memory[sid] = paused
        strategy = slot.strategy
        if paused:
            apply_operator_pause(strategy)
            continue
        apply_operator_resume(
            strategy,
            demoted=_strategy_blocks_resume(slot, strategy, state),
            global_drain=global_drain,
        )


def _slot_manifest_mode(slot: Any) -> str:
    spec = getattr(slot, "spec", None)
    spec_mode = getattr(spec, "mode", None) if spec is not None else None
    if spec_mode in ("live", "paper"):
        return str(spec_mode)
    if getattr(slot, "demoted_from_live", False):
        return "live"
    return str(getattr(slot, "mode", None) or "live")


def _find_slot(slots: Sequence[Any], strategy_id: str) -> Any | None:
    for slot in slots:
        if str(slot.strategy_id) == strategy_id:
            return slot
    return None


def run_strategy_control(
    *,
    action: str,
    argument: str,
    slots: Sequence[Any],
    db_path: str | Path | None,
    global_drain: bool = False,
    paused_memory: dict[str, bool] | None = None,
    small_loss_min_pct: float = 0.06,
    wallet_equity_usdc: float | None = None,
    max_strategy_pct: float = 0.25,
    cash_reserve_pct: float = 0.30,
) -> str:
    """Persist one operator command and apply it on the matching in-process slot."""
    memory = paused_memory if paused_memory is not None else {}
    parts = (argument or "").strip().split()
    sid = parts[0] if parts else ""
    quota_token = " ".join(parts[1:]) if action == "quota" and len(parts) > 1 else ""
    if not sid or (action == "quota" and not quota_token):
        usage = {
            "pause": "/pause <strategy_id>",
            "resume": "/resume <strategy_id>",
            "demote": "/demote <strategy_id>",
            "promote": "/promote <strategy_id>",
            "quota": "/quota <strategy_id> <percent>|auto",
        }.get(action, f"/{action} <strategy_id>")
        return format_operator_control_card(
            strategy_id=sid or "(缺少 strategy_id)",
            action=action,
            new_tier="",
            paused=False,
            message=f"用法：{usage}",
            rejected=False,
        )
    slot = _find_slot(slots, sid)
    if slot is None:
        return format_operator_control_card(
            strategy_id=sid,
            action=action,
            new_tier="",
            paused=False,
            message="清单里没有这个 strategy_id。",
            rejected=True,
        )
    if db_path is None:
        return format_operator_control_card(
            strategy_id=sid,
            action=action,
            new_tier="",
            paused=False,
            message="没有可用的账本，控制记录没有写入。",
            rejected=True,
        )

    manifest_mode = _slot_manifest_mode(slot)
    if action == "pause":
        result = persist_pause(db_path, sid)
        memory[sid] = True
        apply_operator_pause(slot.strategy)
    elif action == "resume":
        result = persist_resume(db_path, sid)
        memory[sid] = False
        apply_operator_resume(
            slot.strategy,
            demoted=result.demoted or _strategy_blocks_resume(slot, slot.strategy, None),
            global_drain=global_drain,
        )
    elif action == "demote":
        result = persist_demote(
            db_path,
            sid,
            reason="manual_demote_to_paper",
            wallet_equity_usdc=wallet_equity_usdc,
        )
        demote = getattr(slot.strategy, "demote_to_paper", None)
        if demote is not None:
            demote(reason=result.reason or "manual_demote_to_paper")
    elif action == "promote":
        result = persist_promote(
            db_path,
            sid,
            reason="manual_promote_probation",
            manifest_mode=manifest_mode,
            small_loss_min_pct=small_loss_min_pct,
            wallet_equity_usdc=wallet_equity_usdc,
        )
        if not result.rejected:
            promote = getattr(slot.strategy, "promote_to_live", None)
            if promote is not None:
                promote(
                    reason=result.reason or "manual_promote_probation",
                    allocated_budget_pct=result.allocated_budget_pct,
                    probation=True,
                )
    elif action == "quota":
        kind, fraction = parse_quota_spec(quota_token)
        if kind == "invalid":
            return format_operator_control_card(
                strategy_id=sid,
                action="quota",
                new_tier="",
                paused=False,
                message="配额无法识别。用法：/quota <strategy_id> <percent>|auto",
                rejected=True,
            )
        result = persist_quota(
            db_path,
            sid,
            slots=slots,
            manifest_mode=manifest_mode,
            quota_fraction=fraction,
            clear=kind == "clear",
            max_strategy_pct=max_strategy_pct,
            cash_reserve_pct=cash_reserve_pct,
        )
        if result.ok and not result.rejected:
            apply_operator_quota(
                slot.strategy,
                None if kind == "clear" else result.allocated_budget_pct,
            )
            if kind == "clear":
                result = OperatorControlResult(
                    ok=result.ok,
                    strategy_id=result.strategy_id,
                    action=result.action,
                    new_tier=result.new_tier,
                    paused=result.paused,
                    changed=result.changed,
                    rejected=result.rejected,
                    demoted=result.demoted,
                    message=result.message + "本进程已取消固定比例。",
                    reason=result.reason,
                    allocated_budget_pct=result.allocated_budget_pct,
                )
            else:
                result = OperatorControlResult(
                    ok=result.ok,
                    strategy_id=result.strategy_id,
                    action=result.action,
                    new_tier=result.new_tier,
                    paused=result.paused,
                    changed=result.changed,
                    rejected=result.rejected,
                    demoted=result.demoted,
                    message=result.message + "本进程已立即按这个比例开仓。",
                    reason=result.reason,
                    allocated_budget_pct=result.allocated_budget_pct,
                )
    else:
        return format_operator_control_card(
            strategy_id=sid,
            action=action,
            new_tier="",
            paused=False,
            message="不认识的操作。",
            rejected=True,
        )
    return format_operator_control_card(
        strategy_id=result.strategy_id,
        action=result.action,
        new_tier=result.new_tier,
        paused=result.paused,
        message=result.message,
        rejected=result.rejected,
    )
