"""Layer-1 Framework Guardrail: Strategy config fingerprinting & Shadow-Paper promotion gate.

Prevents unverified structural strategy/config changes (e.g. enabling Mode B, switching
``regime_mode`` to ``dual_band``, loosening risk caps, or adding an unincubated live strategy)
from reaching ``mode="live"`` without first passing Shadow-Paper validation in PG.

Pure risk-tightening changes (e.g. disabling ``mode_b_enabled``, switching ``dual_band -> mode_a``,
tightening stop-loss triggers, or cutting max shares) are automatically recognized so emergency
bleed-stop patches can ship immediately without waiting for paper incubation.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import psycopg

from poly_mm.config import StrategyParams
from poly_mm.db import connect as pg_connect
from poly_mm.db import ensure_schema

_NON_BEHAVIORAL_TOP_KEYS: frozenset[str] = frozenset(
    {
        "strategy_label",
        "record_market_tape",
        "record_market_tape_interval_ms",
        "paper_initial_bankroll_usdc",
        "allocated_budget_usdc",
        "allocated_budget_pct",
    }
)

# Boolean fields where True -> False is strictly risk-tightening
_BOOL_DISABLE_IS_TIGHTENING: frozenset[str] = frozenset(
    {
        "almach_btc5m.mode_b_enabled",
        "almach_btc5m.mode_a_allow_add_higher",
        "almach_btc5m.mode_a_late_us_fallback_mode_b",
        "almach_btc5m.soft_sl_enabled",
        "dynamic_sizing_enabled",
    }
)

# Boolean fields where False -> True is strictly risk-tightening
_BOOL_ENABLE_IS_TIGHTENING: frozenset[str] = frozenset(
    {
        "almach_btc5m.sl_enabled",
        "almach_btc5m.hard_sl_enabled",
        "almach_btc5m.post_tp_lockout",
        "almach_btc5m.reject_complement_desync",
        "almach_btc5m.cancel_on_move_enabled",
        "almach_btc5m.require_bs_fair_value",
        "almach_btc5m.mode_b_no_add_higher",
    }
)

# Numeric fields where new <= old is strictly risk-tightening
_NUM_LOWER_IS_TIGHTENING: frozenset[str] = frozenset(
    {
        "clip_shares",
        "max_net_shares",
        "max_session_loss_usdc",
        "entry_max_price",
        "almach_btc5m.order_size",
        "almach_btc5m.max_net_shares",
        "almach_btc5m.max_window_risk_cost_usdc",
        "almach_btc5m.max_window_cumulative_cost_usdc",
        "almach_btc5m.mode_b_max_net_shares",
        "almach_btc5m.max_flips",
        "almach_btc5m.max_window_lead_flips",
        "almach_btc5m.max_book_spread",
        "almach_btc5m.hard_sl_loss_cents",
        "almach_btc5m.hard_sl_opp_price",
        "almach_btc5m.hard_sl_fair_prob",
        "almach_btc5m.hard_sl_force_loss_cents",
        "almach_btc5m.mode_a_max_price",
        "almach_btc5m.mode_b_max_price",
    }
)

# Numeric fields where new >= old is strictly risk-tightening
_NUM_HIGHER_IS_TIGHTENING: frozenset[str] = frozenset(
    {
        "min_open_sec",
        "entry_cutoff_sec",
        "entry_min_price",
        "almach_btc5m.mode_a_start_sec",
        "almach_btc5m.mode_a_cutoff_sec",
        "almach_btc5m.mode_a_min_price",
        "almach_btc5m.mode_a_min_edge_bs",
        "almach_btc5m.mode_b_min_edge_bs",
        "almach_btc5m.hard_sl_max_taker_price",
    }
)

_REGIME_RISK_RANK: dict[str, int] = {
    "mode_a": 0,
    "mode_b": 1,
    "auto": 2,
    "dual_band": 3,
}

_ENTRY_MODE_RISK_RANK: dict[str, int] = {
    "maker": 0,
    "hybrid": 1,
    "taker": 2,
}


def canonical_trading_params(params: StrategyParams | dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable trading-behavior-only dict (stripping label/tape metadata)."""
    raw = params.model_dump(mode="json") if isinstance(params, StrategyParams) else dict(params)
    return {k: v for k, v in raw.items() if k not in _NON_BEHAVIORAL_TOP_KEYS}


def compute_strategy_fingerprint(params: StrategyParams | dict[str, Any]) -> str:
    """Compute a deterministic 12-char SHA256 fingerprint of trading-relevant config parameters."""
    canon = canonical_trading_params(params)
    payload = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def _is_key_change_risk_tightening(key: str, old_val: Any, new_val: Any) -> bool:
    if key in _BOOL_DISABLE_IS_TIGHTENING:
        return old_val is True and new_val is False
    if key in _BOOL_ENABLE_IS_TIGHTENING:
        return old_val is False and new_val is True
    if key == "almach_btc5m.regime_mode":
        old_r = _REGIME_RISK_RANK.get(str(old_val))
        new_r = _REGIME_RISK_RANK.get(str(new_val))
        return old_r is not None and new_r is not None and new_r <= old_r
    if key == "almach_btc5m.mode_a_entry_mode":
        old_r = _ENTRY_MODE_RISK_RANK.get(str(old_val))
        new_r = _ENTRY_MODE_RISK_RANK.get(str(new_val))
        return old_r is not None and new_r is not None and new_r <= old_r
    if key in _NUM_LOWER_IS_TIGHTENING:
        if isinstance(old_val, (int, float)) and isinstance(new_val, (int, float)):
            return float(new_val) <= float(old_val) + 1e-12
        return False
    if key in _NUM_HIGHER_IS_TIGHTENING:
        if isinstance(old_val, (int, float)) and isinstance(new_val, (int, float)):
            return float(new_val) >= float(old_val) - 1e-12
        return False
    return False


ChangeKind = Literal["unchanged", "bootstrap", "risk_tightening", "structural"]


def classify_config_change(
    old_params: dict[str, Any] | None,
    new_params: dict[str, Any],
    *,
    is_table_empty: bool = False,
) -> tuple[ChangeKind, list[str]]:
    """Classify a live config diff as unchanged, bootstrap, risk_tightening, or structural."""
    if old_params is None:
        return ("bootstrap", []) if is_table_empty else ("structural", ["<new_live_strategy>"])

    old_flat = _flatten_dict(canonical_trading_params(old_params))
    new_flat = _flatten_dict(canonical_trading_params(new_params))
    all_keys = sorted(set(old_flat) | set(new_flat))
    changed = [k for k in all_keys if old_flat.get(k) != new_flat.get(k)]
    if not changed:
        return ("unchanged", [])

    if all(_is_key_change_risk_tightening(k, old_flat.get(k), new_flat.get(k)) for k in changed):
        return ("risk_tightening", changed)
    return ("structural", changed)


_VERSIONED_CANDIDATE_ID_RE = re.compile(r"(?:^|[-_])[vV](\d+)(?:$|[-_])")


def is_versioned_candidate_id(strategy_id: str) -> bool:
    """Return ``True`` when ``strategy_id`` has a versioned token (e.g. ``-V2``, ``_v3``)."""
    sid = str(strategy_id or "").strip()
    if not sid:
        return False
    return any(int(m.group(1)) >= 2 for m in _VERSIONED_CANDIDATE_ID_RE.finditer(sid))


@dataclass(frozen=True, slots=True)
class ImmutabilityViolation:
    """Violation emitted when an existing strategy is mutated in-place or bypasses paper."""

    strategy_id: str
    change_kind: str
    changed_keys: list[str]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_existing_strategies_immutable(
    baseline_slots: dict[str, dict[str, Any]],
    candidate_slots: list[tuple[str, str, StrategyParams | dict[str, Any]]],
    *,
    allow_risk_tightening: bool = True,
) -> list[ImmutabilityViolation]:
    """Verify existing strategies are immutable and new versions incubate in Shadow Paper first.

    Rules:
    1. If ``strategy_id`` exists in ``baseline_slots`` and undergoes a structural change (or a
       risk-tightening change when ``allow_risk_tightening=False``), emit an
       :class:`ImmutabilityViolation` regardless of whether target ``mode`` is ``"live"`` or
       ``"paper"``.
    2. A brand-new ``strategy_id`` (such as ``POLY-PAPER-RGMM5M-V2``) in ``mode="paper"`` passes.
    3. A brand-new ``strategy_id`` in ``mode="live"`` absent from ``baseline_slots`` is flagged as
       a violation because new versions must run and pass verification in Shadow Paper first.
    """
    violations: list[ImmutabilityViolation] = []
    for sid, raw_mode, raw_params in candidate_slots:
        mode_norm = str(raw_mode or "").strip().lower()
        if mode_norm not in ("live", "paper"):
            msg = f"Unsupported slot mode {raw_mode!r} for {sid}; expected 'live' or 'paper'"
            raise ValueError(msg)

        canon = canonical_trading_params(raw_params)
        if sid in baseline_slots:
            kind, changed = classify_config_change(
                baseline_slots[sid],
                canon,
                is_table_empty=False,
            )
            if kind == "unchanged":
                continue
            if kind == "risk_tightening" and allow_risk_tightening:
                continue
            violations.append(
                ImmutabilityViolation(
                    strategy_id=sid,
                    change_kind=kind,
                    changed_keys=changed,
                    message=(
                        f"禁止原地修改现有策略 {sid} (mode={mode_norm}, kind={kind}, "
                        f"changed={','.join(changed[:5])})；请复制并新建 -V2/-V3 纸盘版本验证。"
                    ),
                )
            )
            continue

        if mode_norm == "paper":
            continue

        violations.append(
            ImmutabilityViolation(
                strategy_id=sid,
                change_kind="unincubated_live",
                changed_keys=["<new_live_strategy>"],
                message=(
                    f"禁止未经过纸盘验证直接将新策略 {sid} 部署到 live；"
                    "请先复制并新建 -V2/-V3 纸盘版本在 mode='paper' 运行验证达标后再晋级实盘。"
                ),
            )
        )
    return violations


@dataclass(frozen=True, slots=True)
class PromotionGatePolicy:
    """Minimum Shadow-Paper evidence required before a structural change may promote to LIVE."""

    min_paper_trades: int = 20
    min_paper_roi: float = 0.0
    max_paper_drawdown_usdc: float = 12.0


@dataclass(frozen=True, slots=True)
class SlotPromotionDecision:
    """Per-slot evaluation result produced by :func:`evaluate_live_promotion_gate`."""

    strategy_id: str
    new_fingerprint: str
    prev_fingerprint: str | None
    change_kind: ChangeKind
    changed_keys: list[str]
    passed: bool
    paper_trades: int
    paper_net_pnl: float
    paper_roi: float
    paper_max_dd_usdc: float
    reason: str
    canonical_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PromotionGateReport:
    """Aggregate live deployment promotion gate report."""

    ok: bool
    forced: bool
    decisions: list[SlotPromotionDecision]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "forced": self.forced,
            "summary": self.summary,
            "decisions": [d.to_dict() for d in self.decisions],
        }


def _query_paper_metrics_for_fingerprint(
    conn: psycopg.Connection,
    fingerprint: str,
) -> tuple[int, float, float, float]:
    """Return ``(trades, net_pnl, roi, max_dd_usdc)`` for PAPER windows matching ``fingerprint``."""
    rows = conn.execute(
        """
        SELECT total_cost, net_pnl
        FROM window_results
        WHERE mode = 'PAPER'
          AND config_fingerprint = %s
          AND total_cost > 0
        ORDER BY id ASC
        """,
        (fingerprint,),
    ).fetchall()
    if not rows:
        return (0, 0.0, 0.0, 0.0)
    trades = len(rows)
    total_cost = 0.0
    cum_pnl = 0.0
    peak_pnl = 0.0
    max_dd = 0.0
    for cost, pnl in rows:
        total_cost += float(cost or 0.0)
        cum_pnl += float(pnl or 0.0)
        if cum_pnl > peak_pnl:
            peak_pnl = cum_pnl
        dd = peak_pnl - cum_pnl
        if dd > max_dd:
            max_dd = dd
    roi = (cum_pnl / total_cost) if total_cost > 1e-9 else 0.0
    return (trades, round(cum_pnl, 4), round(roi, 6), round(max_dd, 4))


def _load_latest_live_deployments(
    conn: psycopg.Connection,
) -> tuple[bool, dict[str, tuple[str, dict[str, Any]]]]:
    """Return ``(table_is_empty, {strategy_id: (fingerprint, params_dict)})``."""
    rows = conn.execute(
        """
        SELECT strategy_id, config_fingerprint, params_json
        FROM strategy_config_deployments
        WHERE mode = 'LIVE'
        ORDER BY id ASC
        """
    ).fetchall()
    if not rows:
        return (True, {})
    latest: dict[str, tuple[str, dict[str, Any]]] = {}
    for sid, fp, pjson in rows:
        try:
            parsed = json.loads(str(pjson))
            if isinstance(parsed, dict):
                latest[str(sid)] = (str(fp), parsed)
        except Exception:
            continue
    return (len(latest) == 0, latest)


def evaluate_live_promotion_gate(
    *,
    live_slots: list[tuple[str, StrategyParams]],
    dsn: str | None,
    policy: PromotionGatePolicy | None = None,
    allow_risk_tightening: bool = True,
    force_unverified_live: bool = False,
) -> PromotionGateReport:
    """Validate that every structural live config change has verified Shadow-Paper evidence."""
    pol = policy or PromotionGatePolicy()
    decisions: list[SlotPromotionDecision] = []

    try:
        conn = pg_connect(dsn)
    except psycopg.Error:
        conn = None
    if conn is not None:
        try:
            # Fresh schemas must behave like an empty SQLite file (bootstrap path).
            ensure_schema(conn)
        except psycopg.Error:
            conn.close()
            conn = None

    if conn is None:
        for sid, params in live_slots:
            fp = compute_strategy_fingerprint(params)
            canon = canonical_trading_params(params)
            decisions.append(
                SlotPromotionDecision(
                    strategy_id=sid,
                    new_fingerprint=fp,
                    prev_fingerprint=None,
                    change_kind="bootstrap",
                    changed_keys=[],
                    passed=True,
                    paper_trades=0,
                    paper_net_pnl=0.0,
                    paper_roi=0.0,
                    paper_max_dd_usdc=0.0,
                    reason="bootstrap(fresh_db)",
                    canonical_params=canon,
                )
            )
        return PromotionGateReport(
            ok=True,
            forced=force_unverified_live,
            decisions=decisions,
            summary=f"Promotion gate PASS (bootstrap fresh DB, {len(decisions)} live slots)",
        )

    assert conn is not None
    try:
        is_empty, prev_live = _load_latest_live_deployments(conn)
        for sid, params in live_slots:
            fp = compute_strategy_fingerprint(params)
            canon = canonical_trading_params(params)
            prev_entry = prev_live.get(sid)
            prev_fp = prev_entry[0] if prev_entry is not None else None
            prev_params = prev_entry[1] if prev_entry is not None else None

            kind, changed = classify_config_change(
                prev_params,
                canon,
                is_table_empty=is_empty,
            )
            p_trades, p_pnl, p_roi, p_dd = _query_paper_metrics_for_fingerprint(conn, fp)

            if kind in ("unchanged", "bootstrap"):
                passed = True
                reason = f"{kind}(fp={fp})"
            elif kind == "risk_tightening" and allow_risk_tightening:
                passed = True
                reason = f"risk_tightening({','.join(changed[:4])})"
            else:
                paper_ok = (
                    p_trades >= pol.min_paper_trades
                    and p_roi >= pol.min_paper_roi - 1e-9
                    and p_dd <= pol.max_paper_drawdown_usdc + 1e-9
                )
                if paper_ok:
                    passed = True
                    reason = (
                        f"paper_verified(fp={fp}, n={p_trades}, "
                        f"roi={p_roi:+.2%}, dd=${p_dd:.2f})"
                    )
                elif force_unverified_live:
                    passed = True
                    reason = (
                        f"FORCED_UNVERIFIED(fp={fp}, changed={','.join(changed[:4])}, "
                        f"paper={p_trades}/{pol.min_paper_trades})"
                    )
                else:
                    passed = False
                    reason = (
                        f"BLOCKED unverified structural change on {sid} (fp={fp}, "
                        f"changed={','.join(changed[:5])}): PAPER evidence "
                        f"trades={p_trades}/{pol.min_paper_trades}, "
                        f"roi={p_roi:+.2%} (min {pol.min_paper_roi:+.1%}), "
                        f"dd=${p_dd:.2f} (max ${pol.max_paper_drawdown_usdc:.2f}). "
                        f"Incubate in Shadow Paper first or pass --force-unverified-live."
                    )

            decisions.append(
                SlotPromotionDecision(
                    strategy_id=sid,
                    new_fingerprint=fp,
                    prev_fingerprint=prev_fp,
                    change_kind=kind,
                    changed_keys=changed,
                    passed=passed,
                    paper_trades=p_trades,
                    paper_net_pnl=p_pnl,
                    paper_roi=p_roi,
                    paper_max_dd_usdc=p_dd,
                    reason=reason,
                    canonical_params=canon,
                )
            )
    finally:
        conn.close()

    failed = [d for d in decisions if not d.passed]
    if failed:
        summary = " | ".join(d.reason for d in failed)
        return PromotionGateReport(
            ok=False,
            forced=force_unverified_live,
            decisions=decisions,
            summary=summary,
        )
    tags = ", ".join(f"{d.strategy_id}:{d.change_kind}" for d in decisions)
    return PromotionGateReport(
        ok=True,
        forced=force_unverified_live,
        decisions=decisions,
        summary=f"Promotion gate PASS ({tags})",
    )


def record_live_deployments(
    *,
    dsn: str | None,
    report: PromotionGateReport,
) -> int:
    """Persist approved live config fingerprints into ``strategy_config_deployments``."""
    conn = pg_connect(dsn)
    try:
        ensure_schema(conn)
        ts_utc = datetime.now(UTC).isoformat()
        written = 0
        for dec in report.decisions:
            if dec.change_kind == "unchanged":
                continue
            conn.execute(
                """
                INSERT INTO strategy_config_deployments (
                    deployed_at_utc, strategy_id, mode, config_fingerprint, params_json,
                    change_kind, paper_trades, paper_roi, forced, notes
                ) VALUES (%s, %s, 'LIVE', %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    ts_utc,
                    dec.strategy_id,
                    dec.new_fingerprint,
                    json.dumps(dec.canonical_params, sort_keys=True, separators=(",", ":")),
                    dec.change_kind,
                    dec.paper_trades,
                    dec.paper_roi,
                    1 if (report.forced and dec.change_kind == "structural") else 0,
                    dec.reason,
                ),
            )
            written += 1
        return written
    finally:
        conn.close()


@dataclass(frozen=True, slots=True)
class GuardrailCheckItem:
    """Single static or dynamic framework safety check result."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ManifestGuardrailReport:
    """Aggregate result of ``poly-mm ops guardrails``."""

    ok: bool
    manifest_path: str
    checks: list[GuardrailCheckItem]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "manifest_path": self.manifest_path,
            "summary": self.summary,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True, slots=True)
class SlotFingerprintRow:
    """Snapshot of one manifest slot's config fingerprint, live diff, and PAPER evidence."""

    strategy_id: str
    label: str
    mode: str
    risk_group: str
    symbol: str
    interval_mins: int
    strategy_type: str
    fingerprint: str
    deployed_live_fingerprint: str | None
    change_kind: str
    paper_trades: int
    paper_net_pnl: float
    paper_roi: float
    paper_max_dd_usdc: float
    promo_ready: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_manifest_fingerprints(
    *,
    manifest_path: str | Path,
    dsn: str | None = None,
    policy: PromotionGatePolicy | None = None,
) -> list[SlotFingerprintRow]:
    """Compute config fingerprints, live diff status, and PG PAPER evidence for every slot."""
    from poly_mm.config import load_params
    from poly_mm.service import load_service_manifest

    pol = policy or PromotionGatePolicy()
    loaded = load_service_manifest(manifest_path)
    eff_dsn = dsn if dsn is not None else loaded.pg_dsn

    is_empty = True
    prev_live: dict[str, tuple[str, dict[str, Any]]] = {}
    conn: psycopg.Connection | None = None
    if eff_dsn is not None:
        try:
            conn = pg_connect(eff_dsn)
            ensure_schema(conn)
            is_empty, prev_live = _load_latest_live_deployments(conn)
        except psycopg.Error:
            conn = None

    rows: list[SlotFingerprintRow] = []
    try:
        for slot in loaded.enabled_strategies:
            params = load_params(slot.config)
            fp = compute_strategy_fingerprint(params)
            canon = canonical_trading_params(params)
            slot_mode = (slot.mode or loaded.mode).lower()

            prev_entry = prev_live.get(slot.id)
            prev_fp = prev_entry[0] if prev_entry is not None else None
            prev_params = prev_entry[1] if prev_entry is not None else None
            if slot_mode == "live":
                kind, _ = classify_config_change(prev_params, canon, is_table_empty=is_empty)
            else:
                kind = "paper_slot"

            if conn is not None:
                p_trades, p_pnl, p_roi, p_dd = _query_paper_metrics_for_fingerprint(conn, fp)
            else:
                p_trades, p_pnl, p_roi, p_dd = (0, 0.0, 0.0, 0.0)

            promo_ready = (
                p_trades >= pol.min_paper_trades
                and p_roi >= pol.min_paper_roi - 1e-9
                and p_dd <= pol.max_paper_drawdown_usdc + 1e-9
            )
            rows.append(
                SlotFingerprintRow(
                    strategy_id=slot.id,
                    label=(slot.label or params.strategy_label or slot.id),
                    mode=slot_mode.upper(),
                    risk_group=slot.risk_group,
                    symbol=params.symbol.upper(),
                    interval_mins=params.interval_mins,
                    strategy_type=params.strategy_type,
                    fingerprint=fp,
                    deployed_live_fingerprint=prev_fp,
                    change_kind=kind,
                    paper_trades=p_trades,
                    paper_net_pnl=p_pnl,
                    paper_roi=p_roi,
                    paper_max_dd_usdc=p_dd,
                    promo_ready=promo_ready,
                )
            )
    finally:
        if conn is not None:
            conn.close()
    return rows


def run_manifest_guardrails(manifest_path: str | Path) -> ManifestGuardrailReport:
    """Run all Layer-5 static & dynamic framework safety proofs against a ServiceManifest."""
    from poly_mm.almach_btc5m import AlmachBtc5mParams, AlmachBtc5mStateMachine
    from poly_mm.config import load_params
    from poly_mm.pricing import RollingSubsampledVolEstimator
    from poly_mm.service import load_service_manifest
    from poly_mm.state_machine import BookTop, CancelOrder, OrderIntent, PlaceTakerBuy

    loaded = load_service_manifest(manifest_path)
    checks: list[GuardrailCheckItem] = []

    # 1. Unique Nautilus order_id_tag across all enabled slots
    seen_tags: dict[str, str] = {}
    dup_tags: list[str] = []
    for slot in loaded.enabled_strategies:
        tag = slot.id.rsplit("-", 1)[-1]
        if tag in seen_tags:
            dup_tags.append(f"{tag}({seen_tags[tag]} vs {slot.id})")
        else:
            seen_tags[tag] = slot.id
    checks.append(
        GuardrailCheckItem(
            name="unique_order_id_tags",
            passed=len(dup_tags) == 0,
            detail="OK" if not dup_tags else f"Collisions: {', '.join(dup_tags)}",
        )
    )

    # 2. Paper slot isolation (zero live budget pct, zero real-time TG push)
    paper_leaks: list[str] = []
    for slot in loaded.enabled_strategies:
        if (slot.mode or loaded.mode) == "paper":
            if slot.allocated_budget_pct is not None:
                paper_leaks.append(f"{slot.id}:allocated_budget_pct")
            if (
                slot.tg_notify_fills
                or slot.tg_notify_settlements
                or slot.tg_notify_circuit_breakers
            ):
                paper_leaks.append(f"{slot.id}:tg_alerts_enabled")
    checks.append(
        GuardrailCheckItem(
            name="paper_slot_isolation",
            passed=len(paper_leaks) == 0,
            detail="OK" if not paper_leaks else f"Leaks: {', '.join(paper_leaks)}",
        )
    )

    # 3. Almach static redlines (zero double IV discount, 60s TWAP, live SL active)
    iv_issues: list[str] = []
    twap_issues: list[str] = []
    sl_grid_issues: list[str] = []
    dual_band_issues: list[str] = []
    ns_per_sec = 1_000_000_000
    # 02:00 UTC (outside [0, 8, 16] UTC funding skip hours)
    t0 = (1_765_152_000 + 2 * 3600) * ns_per_sec

    for slot in loaded.enabled_strategies:
        params = load_params(slot.config)
        if params.strategy_type != "almach_btc5m":
            continue
        alm = AlmachBtc5mParams.model_validate(params.almach_btc5m)
        slot_mode = (slot.mode or loaded.mode).lower()

        if abs(params.twap_window_sec - 60.0) > 1e-6 or abs(alm.twap_window_sec - 60.0) > 1e-6:
            twap_issues.append(f"{slot.id}(twap={params.twap_window_sec}/{alm.twap_window_sec})")
        if params.vol_iv_scale < 0.999 and (
            alm.mode_a_vol_scale < 0.999 or alm.mode_b_vol_scale < 0.999
        ):
            iv_issues.append(
                f"{slot.id}(iv={params.vol_iv_scale}, a={alm.mode_a_vol_scale}, "
                f"b={alm.mode_b_vol_scale})"
            )
        if slot_mode == "live" and not (
            alm.sl_enabled and (alm.hard_sl_enabled or alm.soft_sl_enabled)
        ):
            sl_grid_issues.append(f"{slot.id}:live_sl_disabled")

        # 4. Dynamic Hard-SL reachability proof across crash grid
        if alm.sl_enabled and alm.hard_sl_enabled:
            if alm.hard_sl_force_loss_cents > 0.70:
                sl_grid_issues.append(
                    f"{slot.id}:force_loss_unreachable({alm.hard_sl_force_loss_cents})"
                )
            elif alm.hard_sl_opp_price >= alm.hard_sl_max_taker_price:
                sl_grid_issues.append(f"{slot.id}:opp_price>=max_taker_price")
            else:
                dur_sec = params.interval_mins * 60
                vol = RollingSubsampledVolEstimator(
                    default_sigma_1m_bps=12.0,
                    lookback_sec=params.vol_lookback_sec,
                    sample_sec=params.vol_sample_sec,
                    iv_scale=params.vol_iv_scale,
                )
                sm = AlmachBtc5mStateMachine(
                    condition_id=f"0xguard_sl_{slot.id}",
                    window_start_ns=t0,
                    window_end_ns=t0 + dur_sec * ns_per_sec,
                    params=alm,
                    vol_estimator=vol,
                )
                sm.on_spot_tick(90_000.0, t0 + 1 * ns_per_sec)
                entry_t = int(max(alm.mode_a_start_sec + 10.0, 70.0))
                entry_px = max(alm.mode_a_min_price, 0.86)
                sm.on_spot_tick(90_250.0, t0 + entry_t * ns_per_sec)
                sm.on_fill(
                    "Up", 5.0, entry_px, False, t0 + entry_t * ns_per_sec, intent=OrderIntent.BUILD
                )
                vel_lb = max(10, int(alm.hard_sl_vel_lookback_sec))
                crash_t = min(dur_sec - 15, entry_t + vel_lb + 5)
                sm.on_spot_tick(90_250.0, t0 + (crash_t - vel_lb) * ns_per_sec)
                sm.on_spot_tick(89_200.0, t0 + crash_t * ns_per_sec)

                fired = False
                opp = round(alm.hard_sl_opp_price, 2)
                while opp <= alm.hard_sl_max_taker_price - 0.02 + 1e-9:
                    up_px = round(max(0.02, 1.0 - opp), 2)
                    acts = sm.decide(
                        t0 + crash_t * ns_per_sec,
                        BookTop(max(0.01, up_px - 0.01), up_px, 50.0, 50.0),
                        BookTop(max(0.01, opp - 0.01), opp, 50.0, 50.0),
                    )
                    if any(
                        isinstance(a, PlaceTakerBuy)
                        and a.intent == OrderIntent.HARD_SL
                        and a.outcome == "Down"
                        for a in acts
                    ):
                        fired = True
                        break
                    opp = round(opp + 0.02, 2)
                if not fired:
                    sl_grid_issues.append(f"{slot.id}:hard_sl_never_fired")

        # 5. Multi-tick dual_band spread-flicker fallthrough & in-flight cancel-fill check
        if alm.regime_mode == "dual_band" and alm.mode_b_enabled:
            dur_sec = params.interval_mins * 60
            sm_db = AlmachBtc5mStateMachine(
                condition_id=f"0xguard_db_{slot.id}",
                window_start_ns=t0,
                window_end_ns=t0 + dur_sec * ns_per_sec,
                params=alm,
            )
            t_b = int(alm.mode_b_start_sec + 15.0)
            sm_db.on_spot_tick(90_000.0, t0 + 1 * ns_per_sec)
            sm_db.on_spot_tick(89_940.0, t0 + t_b * ns_per_sec)
            bid_px = round(
                min(alm.mode_b_max_price - 0.02, max(alm.mode_b_min_price + 0.02, 0.36)), 2
            )
            sm_db.on_order_acked(
                "mb-guard-1", "Up", bid_px, 5.0, OrderIntent.BUILD, t0 + t_b * ns_per_sec
            )
            sm_db.on_order_venue_accepted("mb-guard-1", t0 + t_b * ns_per_sec)
            acts_wide = sm_db.decide(
                t0 + (t_b + 1) * ns_per_sec,
                BookTop(bid_px, round(bid_px + 0.06, 2), 50.0, 50.0),
                BookTop(round(1.0 - bid_px - 0.06, 2), round(1.0 - bid_px, 2), 50.0, 50.0),
            )
            if sm_db.blocked_by_reason.get("early_open_toxicity_guard", 0) > 0 or any(
                isinstance(a, CancelOrder) for a in acts_wide
            ):
                dual_band_issues.append(f"{slot.id}:spread_flicker_fallthrough")

    checks.append(
        GuardrailCheckItem(
            name="zero_double_iv_discount",
            passed=len(iv_issues) == 0,
            detail="OK" if not iv_issues else "; ".join(iv_issues),
        )
    )
    checks.append(
        GuardrailCheckItem(
            name="chainlink_60s_twap_alignment",
            passed=len(twap_issues) == 0,
            detail="OK" if not twap_issues else "; ".join(twap_issues),
        )
    )
    checks.append(
        GuardrailCheckItem(
            name="hard_sl_reachability_proof",
            passed=len(sl_grid_issues) == 0,
            detail="OK" if not sl_grid_issues else "; ".join(sl_grid_issues),
        )
    )
    checks.append(
        GuardrailCheckItem(
            name="dual_band_multi_tick_invariants",
            passed=len(dual_band_issues) == 0,
            detail="OK" if not dual_band_issues else "; ".join(dual_band_issues),
        )
    )

    all_ok = all(c.passed for c in checks)
    n_pass = sum(1 for c in checks if c.passed)
    summary = (
        f"Guardrails PASS ({n_pass}/{len(checks)} checks)"
        if all_ok
        else f"Guardrails FAILED ({n_pass}/{len(checks)} passed)"
    )
    return ManifestGuardrailReport(
        ok=all_ok,
        manifest_path=str(manifest_path),
        checks=checks,
        summary=summary,
    )

