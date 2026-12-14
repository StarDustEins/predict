"""Read-only PostgreSQL + ServiceManifest query engine with transparent demo fallback."""

from __future__ import annotations

import importlib.metadata
import json
import random
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import psycopg

from poly_mm.api.schemas import (
    BtcKlinesResponse,
    CheckpointRow,
    CheckpointsResponse,
    DataSource,
    EndpointLatencySnapshot,
    EquityPoint,
    ExecutionDiagnosticsResponse,
    ExecutionDiagnosticsRow,
    FillRow,
    HealthResponse,
    KlinePoint,
    MaintenanceRunRow,
    ModeFilter,
    NetworkLatencySnapshot,
    OpsResponse,
    OverviewKpis,
    OverviewResponse,
    RegimeExecutionStats,
    ReportItem,
    ReportsListResponse,
    RiskActionResponse,
    RiskDecisionRow,
    RiskEventRow,
    RiskResponse,
    ServerHealthSnapshot,
    StrategiesListResponse,
    StrategyDetailResponse,
    StrategySummary,
    TradesResponse,
    TradesTab,
    WindowResultRow,
)
from poly_mm.config import StrategyParams, load_params
from poly_mm.db import connect as pg_connect
from poly_mm.db import read_service_boot, resolve_dsn
from poly_mm.ledger_book import LedgerStrategySpec, books_from_manifest
from poly_mm.operator_control import (
    describe_demote,
    describe_paper_promote,
    describe_pause,
    describe_promote,
    describe_resume,
    persist_demote,
    persist_pause,
    persist_promote,
    persist_quota,
    persist_resume,
    resolve_quota,
)
from poly_mm.ops.diagnostics import (
    DEFAULT_LATENCY_TARGETS,
    collect_server_health,
    run_network_latency_suite,
)
from poly_mm.risk_allocator import (
    BetSizeMode,
    PersistedRiskState,
    PortfolioAllocationPlan,
    RiskTier,
    StrategyPerformanceMetrics,
    evaluate_portfolio_risk,
)
from poly_mm.service import (
    ServiceManifest,
    StrategySlotSpec,
    _resolve_unique_strategy_ids,
    load_service_manifest,
)
from poly_mm.storage import PROVISIONAL_RESOLUTION_SOURCE, TradeStore

_BJ_TZ = timezone(timedelta(hours=8))
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST_PATH = Path("config/research/live_service_btc_hybrid_1h_har.json")
DEFAULT_REPORTS_DIR = Path("data/reports")


def _pkg_version() -> str:
    try:
        return importlib.metadata.version("poly-mm")
    except importlib.metadata.PackageNotFoundError:
        return "1.0.0"


def _resolve_repo_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.exists() or path.is_absolute():
        return path
    repo_candidate = _REPO_ROOT / path
    if repo_candidate.exists():
        return repo_candidate
    return path


def _display_config_path(raw: str) -> str:
    try:
        rel = Path(raw).resolve().relative_to(_REPO_ROOT.resolve())
        return str(rel)
    except ValueError:
        return raw


def _format_bj(dt_utc: datetime) -> str:
    return dt_utc.astimezone(_BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _short_label_from_bj(ts_bj: str) -> str:
    # "YYYY-MM-DD HH:MM:SS" -> "MM-DD HH:MM"
    if len(ts_bj) >= 16:
        return ts_bj[5:16]
    return ts_bj


def _redact_dsn(dsn: str | None) -> str | None:
    """Mask the password in a DSN for display purposes (e.g. /api/health)."""
    if not dsn or "://" not in dsn:
        return dsn
    scheme, rest = dsn.split("://", 1)
    if "@" not in rest:
        return dsn
    creds, host = rest.split("@", 1)
    user = creds.split(":", 1)[0]
    return f"{scheme}://{user}:***@{host}"


def _connect_pg(dsn: str | None) -> psycopg.Connection:
    """Open a dict-row read connection to the PG ledger (5s connect timeout)."""
    conn = pg_connect(dsn)
    conn.row_factory = psycopg.rows.dict_row
    return conn


def _pg_reachable(dsn: str | None) -> bool:
    try:
        conn = pg_connect(dsn)
    except psycopg.Error:
        return False
    try:
        conn.execute("SELECT 1")
    except psycopg.Error:
        return False
    finally:
        conn.close()
    return True


@dataclass(frozen=True, slots=True)
class _ResolvedSlot:
    strategy_id: str
    label: str
    slot: StrategySlotSpec
    params: StrategyParams
    mode: Literal["live", "paper"]
    enabled: bool
    use_binance_feed: bool
    feed_label: str
    symbol: str
    interval_mins: int
    strategy_type: str
    config_path: str
    base_weight_pct: float


@dataclass
class _DemoDataset:
    windows: list[WindowResultRow]
    fills: list[FillRow]
    checkpoints: list[CheckpointRow]
    risk_events: list[RiskEventRow]
    maintenance_runs: list[MaintenanceRunRow]
    latency: NetworkLatencySnapshot
    wallet_equity_usdc: float


def _row_to_window(row: Any) -> WindowResultRow:
    r = dict(row)
    return WindowResultRow(
        id=int(r["id"]),
        settled_at_utc=str(r["settled_at_utc"]),
        settled_at_bj=str(r["settled_at_bj"]),
        mode=str(r["mode"]).upper(),
        strategy_id=str(r.get("strategy_id") or ""),
        symbol=str(r["symbol"]).upper(),
        interval_mins=int(r["interval_mins"]),
        condition_id=str(r["condition_id"]),
        winner=str(r["winner"]),
        resolution_source=str(r["resolution_source"]),
        side_traded=str(r["side_traded"]),
        spot_open=float(r["spot_open"]) if r.get("spot_open") is not None else None,
        spot_close=float(r["spot_close"]) if r.get("spot_close") is not None else None,
        up_shares=float(r["up_shares"]),
        dn_shares=float(r["dn_shares"]),
        merged_shares=float(r["merged_shares"]),
        total_cost=float(r["total_cost"]),
        total_fees=float(r["total_fees"]),
        payout=float(r["payout"]),
        net_pnl=float(r["net_pnl"]),
        cumulative_pnl=float(r["cumulative_pnl"]),
        maker_fills=int(r["maker_fills"]),
        taker_fills=int(r["taker_fills"]),
        flips=int(r["flips"]),
    )


def _opt_float(val: Any) -> float | None:
    return float(val) if val is not None else None


def _percentile_cont_95(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = 0.95 * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] + frac * (s[hi] - s[lo])


def _row_to_fill(row: Any) -> FillRow:
    r = dict(row)
    return FillRow(
        id=int(r["id"]),
        ts_utc=str(r["ts_utc"]),
        ts_bj=str(r["ts_bj"]),
        mode=str(r["mode"]).upper(),
        strategy_id=str(r.get("strategy_id") or ""),
        symbol=str(r["symbol"]).upper(),
        interval_mins=int(r["interval_mins"]),
        condition_id=str(r["condition_id"]),
        order_id=str(r["order_id"]),
        outcome=str(r["outcome"]),
        side=str(r["side"]).upper(),
        intent=str(r["intent"]),
        liquidity=str(r["liquidity"]).upper(),
        qty=float(r["qty"]),
        price=float(r["price"]),
        notional=float(r["notional"]),
        fee=float(r["fee"]),
        adverse_inflight=bool(r.get("adverse_inflight", 0)),
        spot_mid=_opt_float(r.get("spot_mid")),
        signal_ask=_opt_float(r.get("signal_ask")),
        limit_price=_opt_float(r.get("limit_price")),
        slippage_cents=_opt_float(r.get("slippage_cents")),
        submit_to_fill_ms=_opt_float(r.get("submit_to_fill_ms")),
        book_age_ms=_opt_float(r.get("book_age_ms")),
        spot_lag_ms=_opt_float(r.get("spot_lag_ms")),
        entry_regime=str(r.get("entry_regime") or ""),
        exec_channel=str(r.get("exec_channel") or ""),
    )


def query_execution_diagnostics(
    dsn: str | None = None,
    *,
    strategy_id: str | None = None,
    mode: str | None = None,
    since_hours: float | None = None,
) -> list[ExecutionDiagnosticsRow]:
    """Query mechanism-vs-strategy execution diagnostics from PostgreSQL."""
    raw_rows = TradeStore.query_execution_diagnostics(
        dsn,
        strategy_id=strategy_id,
        mode=mode,
        since_hours=since_hours,
    )
    return [ExecutionDiagnosticsRow.model_validate(r) for r in raw_rows]


def _row_to_checkpoint(
    row: Any,
    *,
    mode: str = "LIVE",
    strategy_label: str | None = None,
) -> CheckpointRow:
    r = dict(row)
    return CheckpointRow(
        strategy_id=str(r["strategy_id"]),
        mode=mode.upper(),
        strategy_label=strategy_label,
        condition_id=str(r["condition_id"]),
        symbol=str(r["symbol"]).upper(),
        interval_mins=int(r["interval_mins"]),
        window_start_ns=int(r["window_start_ns"]),
        window_end_ns=int(r["window_end_ns"]),
        up_shares=float(r["up_shares"]),
        dn_shares=float(r["dn_shares"]),
        merged_shares=float(r["merged_shares"]),
        total_cost=float(r["total_cost"]),
        total_fees=float(r["total_fees"]),
        side_traded=str(r.get("side_traded") or ""),
        spot_open=float(r["spot_open"]) if r.get("spot_open") is not None else None,
        maker_fills=int(r.get("maker_fills", 0)),
        taker_fills=int(r.get("taker_fills", 0)),
        flips=int(r.get("flips", 0)),
        dominant_vwap=(
            float(r["dominant_vwap"]) if r.get("dominant_vwap") is not None else None
        ),
        tp_cycles=int(r.get("tp_cycles", 0)),
        pending_redeem_usdc=float(r.get("pending_redeem_usdc", 0.0)),
        updated_at_utc=str(r["updated_at_utc"]),
    )


def _window_was_traded(window: WindowResultRow) -> bool:
    """A settled window counts as a shot when it spent capital or booked PnL."""
    return window.total_cost > 1e-9 or abs(window.net_pnl) > 1e-9


def _activity_by_strategy(
    windows: list[WindowResultRow],
) -> dict[tuple[str, str], tuple[int, int, float | None, str]]:
    """Map (strategy_id, MODE) to settled, traded, participation %, last BJ time.

    Rows stay in input order. Callers pass windows oldest-first, so the last row
    is the latest settlement for that slot.
    """
    grouped: dict[tuple[str, str], list[WindowResultRow]] = {}
    for window in windows:
        grouped.setdefault((window.strategy_id, window.mode.upper()), []).append(window)
    activity: dict[tuple[str, str], tuple[int, int, float | None, str]] = {}
    for key, rows in grouped.items():
        settled = len(rows)
        traded = sum(1 for row in rows if _window_was_traded(row))
        pct = round((traded / settled) * 100.0, 2) if settled else None
        activity[key] = (settled, traded, pct, rows[-1].settled_at_bj)
    return activity


def _strategy_activity_fields(
    activity: dict[tuple[str, str], tuple[int, int, float | None, str]],
    open_keys: set[tuple[str, str]],
    strategy_id: str,
    mode: str,
) -> dict[str, Any]:
    key = (strategy_id, mode.upper())
    settled, traded, pct, last_bj = activity.get(key, (0, 0, None, ""))
    return {
        "settled_windows": settled,
        "participation_trades": traded,
        "participation_pct": pct,
        "in_position": key in open_keys,
        "last_settled_at_bj": last_bj,
    }


def _compute_metrics_from_windows(
    windows: list[WindowResultRow],
    *,
    strategy_id: str,
    label: str,
    base_weight_pct: float,
    mode: str = "LIVE",
    rolling_window: int = 10,
    since_utc: str | None = None,
    demoted_at_utc: str | None = None,
    dust_streak_min_cost_usdc: float = 0.50,
) -> StrategyPerformanceMetrics:
    target_mode = mode.upper()
    primary = [
        w
        for w in windows
        if w.strategy_id == strategy_id
        and w.mode == target_mode
        and _window_was_traded(w)
        and (since_utc is None or w.settled_at_utc >= since_utc)
    ]
    trades = len(primary)
    wins = 0
    losses = 0
    net_pnl = 0.0
    total_cost = 0.0
    peak_pnl = 0.0
    cur_dd = 0.0
    streak = 0
    min_streak_cost = max(0.0, float(dust_streak_min_cost_usdc))

    for w in primary:
        total_cost += w.total_cost
        net_pnl += w.net_pnl
        counts_for_streak = w.total_cost >= min_streak_cost - 1e-9
        if w.net_pnl > 1e-6:
            wins += 1
            if counts_for_streak:
                streak = 0
        elif w.net_pnl < -1e-6:
            losses += 1
            if counts_for_streak:
                streak += 1
        if net_pnl > peak_pnl:
            peak_pnl = net_pnl
        cur_dd = max(0.0, peak_pnl - net_pnl)

    roll = primary[-max(1, int(rolling_window)) :] if primary else []
    roll_trades = len(roll)
    roll_wins = sum(1 for w in roll if w.net_pnl > 1e-6)
    roll_losses = sum(1 for w in roll if w.net_pnl < -1e-6)
    roll_pnl = sum(w.net_pnl for w in roll)
    roll_cost = sum(w.total_cost for w in roll)

    p_trades = p_wins = p_losses = 0
    p_pnl = p_cost = 0.0
    if demoted_at_utc:
        paper_rows = [
            w
            for w in windows
            if w.strategy_id == strategy_id
            and w.mode == "PAPER"
            and w.resolution_source != PROVISIONAL_RESOLUTION_SOURCE
            and _window_was_traded(w)
            and w.settled_at_utc >= demoted_at_utc
        ]
        p_trades = len(paper_rows)
        p_wins = sum(1 for w in paper_rows if w.net_pnl > 1e-6)
        p_losses = sum(1 for w in paper_rows if w.net_pnl < -1e-6)
        p_pnl = sum(w.net_pnl for w in paper_rows)
        p_cost = sum(w.total_cost for w in paper_rows)

    return StrategyPerformanceMetrics(
        strategy_id=strategy_id,
        label=label,
        base_weight_pct=base_weight_pct,
        trades=trades,
        wins=wins,
        losses=losses,
        net_pnl=net_pnl,
        total_cost=total_cost,
        peak_pnl=peak_pnl,
        drawdown_usdc=cur_dd,
        rolling_trades=roll_trades,
        rolling_wins=roll_wins,
        rolling_losses=roll_losses,
        rolling_pnl=roll_pnl,
        rolling_cost=roll_cost,
        consecutive_losses=streak,
        paper_trades_since_demotion=p_trades,
        paper_wins_since_demotion=p_wins,
        paper_losses_since_demotion=p_losses,
        paper_pnl_since_demotion=p_pnl,
        paper_cost_since_demotion=p_cost,
    )


def _build_equity_curve(windows: list[WindowResultRow]) -> list[EquityPoint]:
    points: list[EquityPoint] = []
    cum_pnl = 0.0
    live_cum = 0.0
    paper_cum = 0.0
    peak_pnl = 0.0
    for w in windows:
        pnl = float(w.net_pnl)
        cum_pnl += pnl
        if w.mode == "LIVE":
            live_cum += pnl
        else:
            paper_cum += pnl
        if cum_pnl > peak_pnl:
            peak_pnl = cum_pnl
        dd = max(0.0, peak_pnl - cum_pnl)
        points.append(
            EquityPoint(
                ts_utc=w.settled_at_utc,
                ts_bj=w.settled_at_bj,
                label=_short_label_from_bj(w.settled_at_bj),
                cumulative_pnl=round(cum_pnl, 4),
                window_pnl=round(pnl, 4),
                live_pnl=round(live_cum, 4),
                paper_pnl=round(paper_cum, 4),
                drawdown=round(dd, 4),
            )
        )
    return points


def _session_stats(
    windows: list[WindowResultRow],
    *,
    strategy_id: str,
    since_utc: str | None,
) -> tuple[int, int, int, float]:
    """Current-session (since service boot) stats across ALL modes for a strategy.

    Mirrors the Telegram summary card scope: the daemon's in-memory counters
    accumulate every settled window of the strategy since boot, regardless of
    LIVE/PAPER attribution changes mid-session (e.g. demotion).
    """
    if not since_utc:
        return 0, 0, 0, 0.0
    rows = [
        w
        for w in windows
        if w.strategy_id == strategy_id
        and _window_was_traded(w)
        and w.settled_at_utc >= since_utc
    ]
    wins = sum(1 for w in rows if w.net_pnl > 1e-6)
    losses = sum(1 for w in rows if w.net_pnl < -1e-6)
    return len(rows), wins, losses, round(sum(w.net_pnl for w in rows), 4)


_BINANCE_KLINE_HOSTS = ("https://api.binance.com", "https://data-api.binance.vision")
_KLINE_CACHE: dict[tuple[str, str, int], tuple[float, BtcKlinesResponse]] = {}
_KLINE_CACHE_TTL_SEC = 20.0
_KLINE_CACHE_LOCK = threading.Lock()


def fetch_btc_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1m",
    limit: int = 240,
) -> BtcKlinesResponse:
    """Fetch recent Binance spot klines server-side (overview BTC chart).

    The console server runs outside Binance's geo-block, so this avoids the
    browser-side 451 failure. Falls back to the public vision host, caches
    for ``_KLINE_CACHE_TTL_SEC``, and returns an empty ``unavailable``
    payload instead of raising so the UI can render its empty state.
    """
    symbol = (symbol or "BTCUSDT").upper()
    interval = interval if interval in {"1m", "3m", "5m", "15m", "1h"} else "1m"
    limit = max(1, min(int(limit), 1000))
    key = (symbol, interval, limit)
    now = time.monotonic()
    with _KLINE_CACHE_LOCK:
        cached = _KLINE_CACHE.get(key)
        if cached is not None and now - cached[0] < _KLINE_CACHE_TTL_SEC:
            return cached[1]

    qs = urllib.parse.urlencode(
        {"symbol": symbol, "interval": interval, "limit": limit}
    )
    points: list[KlinePoint] = []
    for host in _BINANCE_KLINE_HOSTS:
        try:
            req = urllib.request.Request(
                f"{host}/api/v3/klines?{qs}",
                headers={"User-Agent": "poly-mm-console/1.0"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            points = [
                KlinePoint(
                    t=int(row[0]),
                    o=float(row[1]),
                    h=float(row[2]),
                    l=float(row[3]),
                    c=float(row[4]),
                    v=float(row[5]),
                )
                for row in raw
            ]
            break
        except Exception:
            points = []
    result = BtcKlinesResponse(
        symbol=symbol,
        interval=interval,
        data_source="binance" if points else "unavailable",
        points=points,
    )
    with _KLINE_CACHE_LOCK:
        _KLINE_CACHE[key] = (now, result)
    return result


class ConsoleBackend:
    """Unified read/write data layer for the Poly-MM v1.0 FastAPI console."""

    def __init__(
        self,
        *,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        pg_dsn: str | None = None,
        wallet_equity_usdc: float | None = None,
        demo_fallback: bool = True,
        reports_dir: str | Path = DEFAULT_REPORTS_DIR,
        service_unit: str = "poly-mm.service",
    ) -> None:
        self.manifest_path = _resolve_repo_path(manifest_path).resolve()
        self.manifest: ServiceManifest = load_service_manifest(self.manifest_path)
        self.pg_dsn = pg_dsn if pg_dsn is not None else self.manifest.pg_dsn
        self.wallet_equity_usdc = wallet_equity_usdc
        self.demo_fallback = demo_fallback
        self.reports_dir = _resolve_repo_path(reports_dir)
        self.service_unit = service_unit

        self._lock = threading.Lock()
        self._slots: list[_ResolvedSlot] = self._resolve_slots()
        self._slot_map: dict[str, _ResolvedSlot] = {s.strategy_id: s for s in self._slots}
        self._ledger_books: list[LedgerStrategySpec] = books_from_manifest(self.manifest)
        self._ledger_map: dict[str, LedgerStrategySpec] = {
            book.id: book for book in self._ledger_books
        }
        self._cached_latency: NetworkLatencySnapshot | None = None
        self._demo_dataset: _DemoDataset | None = None
        self._demo_risk_overrides: dict[str, PersistedRiskState] = {}
        self._demo_risk_events: list[RiskEventRow] = []
        self._demo_paused: dict[str, bool] = {}
        self._session_start_utc: str | None | bool = False  # False = unresolved

    def _session_start(self, source: DataSource) -> str | None:
        """Persisted service-boot marker (ISO UTC), shared with the TG card scope."""
        if self._session_start_utc is not False:
            return self._session_start_utc  # type: ignore[return-value]
        start: str | None = None
        if source != "demo":
            start = read_service_boot(self.pg_dsn, self.manifest.service_name)
        self._session_start_utc = start
        return start

    def _resolve_slots(self) -> list[_ResolvedSlot]:
        all_slots = list(self.manifest.strategies)
        params_list = [load_params(slot.config) for slot in all_slots]
        sids = _resolve_unique_strategy_ids(
            all_slots, params_list, mode=self.manifest.mode
        )

        enabled_live_indices = [
            idx
            for idx, slot in enumerate(all_slots)
            if slot.enabled and (slot.mode or self.manifest.mode) == "live"
        ]
        raw_bases: dict[int, float] = {}
        for idx in enabled_live_indices:
            slot = all_slots[idx]
            p = params_list[idx]
            raw_bases[idx] = float(
                slot.allocated_budget_pct
                or p.allocated_budget_pct
                or (1.0 / max(1, len(enabled_live_indices)))
            )
        base_sum = sum(raw_bases.values()) or 1.0
        norm_bases = {
            idx: (b / base_sum if base_sum > 1.0 else b) for idx, b in raw_bases.items()
        }

        resolved: list[_ResolvedSlot] = []
        for idx, (slot, p, sid) in enumerate(
            zip(all_slots, params_list, sids, strict=True)
        ):
            eff_mode: Literal["live", "paper"] = slot.mode or self.manifest.mode
            use_bn = (
                slot.use_binance_feed
                if slot.use_binance_feed is not None
                else self.manifest.use_binance_feed
            )
            resolved.append(
                _ResolvedSlot(
                    strategy_id=sid.value,
                    label=slot.label or p.strategy_label or sid.value,
                    slot=slot,
                    params=p,
                    mode=eff_mode,
                    enabled=slot.enabled,
                    use_binance_feed=use_bn,
                    feed_label="Polymarket + Binance" if use_bn else "Pure Polymarket",
                    symbol=p.symbol.strip().upper().removesuffix("USDT"),
                    interval_mins=p.interval_mins,
                    strategy_type=p.strategy_type,
                    config_path=_display_config_path(slot.config),
                    base_weight_pct=round(norm_bases.get(idx, 0.0), 6),
                )
            )
        return resolved

    # ------------------------------------------------------------------
    # Data source detection
    # ------------------------------------------------------------------

    def _has_real_pg_rows(self) -> bool:
        try:
            conn = _connect_pg(self.pg_dsn)
        except psycopg.Error:
            return False
        try:
            row = conn.execute("SELECT 1 FROM window_results LIMIT 1").fetchone()
            return row is not None
        except psycopg.Error:
            return False
        finally:
            conn.close()

    def data_source(self) -> DataSource:
        if self.demo_fallback and not self._has_real_pg_rows():
            return "demo"
        return "pg"

    # ------------------------------------------------------------------
    # Deterministic demo dataset (generated from actual ServiceManifest)
    # ------------------------------------------------------------------

    def _get_demo_dataset(self) -> _DemoDataset:
        with self._lock:
            if self._demo_dataset is None:
                self._demo_dataset = self._build_demo_dataset()
                self._demo_risk_events = list(self._demo_dataset.risk_events)
            return self._demo_dataset

    def _build_demo_dataset(self) -> _DemoDataset:
        rng = random.Random(20260401)
        now = datetime.now(UTC).replace(second=0, microsecond=0)
        now = now - timedelta(minutes=now.minute % 5)

        spot_anchors: dict[str, float] = {
            "BTC": 84250.0,
            "ETH": 2180.0,
            "SOL": 142.5,
        }

        # (num_windows, win_pattern_bools, avg_cost, win_roi, loss_roi, maker_bias)
        live_profiles: list[tuple[int, list[bool], float, float, float, float]] = [
            # Strong PROFIT flagship
            (8, [True, True, False, True, True, True, False, True], 48.0, 0.145, -0.095, 0.78),
            # Mild SMALL_LOSS canary -> triggers SMALL_LOSS tier naturally
            (6, [True, False, True, False, False, False], 18.0, 0.085, -0.078, 0.35),
            # Strong PROFIT 1h HAR-MR
            (7, [True, False, True, True, True, False, True], 42.0, 0.132, -0.088, 0.42),
            # Solid PROFIT TWAP-15m
            (5, [True, True, False, True, True], 24.0, 0.118, -0.082, 0.25),
            # Solid PROFIT TWAP-1h
            (4, [True, False, True, True], 26.0, 0.125, -0.075, 0.30),
            # WARMUP (< min_trades_for_eval=3)
            (2, [True, True], 22.0, 0.110, -0.080, 0.30),
        ]
        paper_profiles: list[tuple[int, list[bool], float, float, float, float]] = [
            (5, [True, False, True, True, True], 20.0, 0.115, -0.085, 0.65),
            (5, [True, True, False, False, True], 16.0, 0.105, -0.090, 0.40),
            (4, [False, True, True, True], 15.0, 0.128, -0.092, 0.45),
        ]

        raw_events: list[tuple[datetime, _ResolvedSlot, bool, float, float, float, float]] = []
        live_idx = 0
        paper_idx = 0
        for slot in self._slots:
            if not slot.enabled:
                continue
            if slot.mode == "live":
                prof = live_profiles[live_idx % len(live_profiles)]
                live_idx += 1
            else:
                prof = paper_profiles[paper_idx % len(paper_profiles)]
                paper_idx += 1
            count, pattern, avg_cost, win_roi, loss_roi, maker_bias = prof
            step_mins = max(15, min(slot.interval_mins, 60))
            for k in range(count):
                age_mins = (count - k) * step_mins + rng.randint(2, 11)
                ts = now - timedelta(minutes=age_mins)
                is_win = pattern[k % len(pattern)]
                raw_events.append((ts, slot, is_win, avg_cost, win_roi, loss_roi, maker_bias))

        raw_events.sort(key=lambda item: item[0])

        windows: list[WindowResultRow] = []
        fills: list[FillRow] = []
        cum_by_mode: dict[str, float] = {"LIVE": 0.0, "PAPER": 0.0}
        fill_id = 1

        for win_idx, (ts_utc, slot, is_win, avg_cost, win_roi, loss_roi, maker_bias) in enumerate(
            raw_events, start=1
        ):
            mode_up = slot.mode.upper()
            base_spot = spot_anchors.get(slot.symbol, 100.0)
            drift_pct = rng.uniform(-0.008, 0.008)
            spot_open = round(base_spot * (1.0 + drift_pct), 2)
            fav_up = (win_idx + len(slot.strategy_id)) % 2 == 0
            side_traded = "UP" if fav_up else "DOWN"
            winner = side_traded if is_win else ("DOWN" if fav_up else "UP")
            close_move = rng.uniform(0.0008, 0.0038)
            if winner == "UP":
                spot_close = round(spot_open * (1.0 + close_move), 2)
            else:
                spot_close = round(spot_open * (1.0 - close_move), 2)

            total_cost = round(avg_cost * rng.uniform(0.88, 1.14), 4)
            roi = (win_roi if is_win else loss_roi) * rng.uniform(0.85, 1.15)
            net_pnl = round(total_cost * roi, 4)
            n_fills = 2 if total_cost < 30.0 else 3
            maker_fills = sum(1 for _ in range(n_fills) if rng.random() < maker_bias)
            taker_fills = n_fills - maker_fills
            total_fees = round(taker_fills * total_cost * 0.0065 / max(1, n_fills), 4)
            payout = round(max(0.0, total_cost + net_pnl + total_fees), 4)

            entry_px = round(rng.uniform(0.56, 0.78), 2)
            primary_shares = round(total_cost / entry_px, 2)
            hedge_shares = round(primary_shares * rng.uniform(0.0, 0.25), 2) if maker_fills else 0.0
            merged_shares = round(min(primary_shares, hedge_shares), 2)
            up_shares = primary_shares if side_traded == "UP" else hedge_shares
            dn_shares = hedge_shares if side_traded == "UP" else primary_shares

            cum_by_mode[mode_up] = round(cum_by_mode[mode_up] + net_pnl, 4)
            cond_id = f"0x{win_idx:04x}{abs(hash(slot.strategy_id)) % 0xFFFFFFFF:08x}"
            ts_bj = _format_bj(ts_utc)

            windows.append(
                WindowResultRow(
                    id=win_idx,
                    settled_at_utc=ts_utc.isoformat(),
                    settled_at_bj=ts_bj,
                    mode=mode_up,
                    strategy_id=slot.strategy_id,
                    symbol=slot.symbol,
                    interval_mins=slot.interval_mins,
                    condition_id=cond_id,
                    winner=winner,
                    resolution_source="polymarket_clob",
                    side_traded=side_traded,
                    spot_open=spot_open,
                    spot_close=spot_close,
                    up_shares=up_shares,
                    dn_shares=dn_shares,
                    merged_shares=merged_shares,
                    total_cost=total_cost,
                    total_fees=total_fees,
                    payout=payout,
                    net_pnl=net_pnl,
                    cumulative_pnl=cum_by_mode[mode_up],
                    maker_fills=maker_fills,
                    taker_fills=taker_fills,
                    flips=1 if (hedge_shares > 0 and not is_win) else 0,
                )
            )

            # Generate matching FillRow records
            remaining_maker = maker_fills
            per_fill_cost = total_cost / n_fills
            for f_idx in range(n_fills):
                is_maker = remaining_maker > 0
                if is_maker:
                    remaining_maker -= 1
                liq = "MAKER" if is_maker else "TAKER"
                f_ts = ts_utc - timedelta(
                    seconds=max(15, int(slot.interval_mins * 35) - f_idx * 45)
                )
                f_price = round(min(0.95, max(0.05, entry_px + (f_idx - 1) * 0.01)), 3)
                f_qty = round(per_fill_cost / f_price, 2)
                f_fee = 0.0 if is_maker else round(total_fees / max(1, taker_fills), 4)
                f_notional = round(f_qty * f_price + f_fee, 4)
                f_outcome = (
                    side_traded
                    if f_idx < n_fills - 1 or hedge_shares <= 0
                    else ("DOWN" if side_traded == "UP" else "UP")
                )
                f_intent = (
                    "BUILD"
                    if f_idx == 0
                    else ("HEDGE" if f_outcome != side_traded else "ADD")
                )
                exec_ch = "LIVE" if mode_up == "LIVE" else "SHADOW_PAPER"
                sig_ask = round(max(0.01, f_price - (0.005 if mode_up == "LIVE" else 0.001)), 4)
                slip_c = round((f_price - sig_ask) * 100.0, 4)
                fills.append(
                    FillRow(
                        id=fill_id,
                        ts_utc=f_ts.isoformat(),
                        ts_bj=_format_bj(f_ts),
                        mode=mode_up,
                        strategy_id=slot.strategy_id,
                        symbol=slot.symbol,
                        interval_mins=slot.interval_mins,
                        condition_id=cond_id,
                        order_id=f"ord-{win_idx:04d}-{f_idx + 1}",
                        outcome=f_outcome,
                        side="BUY",
                        intent=f_intent,
                        liquidity=liq,
                        qty=f_qty,
                        price=f_price,
                        notional=f_notional,
                        fee=f_fee,
                        adverse_inflight=False,
                        spot_mid=round((spot_open + spot_close) / 2.0, 2),
                        signal_ask=sig_ask,
                        limit_price=round(min(0.99, f_price + 0.01), 4),
                        slippage_cents=slip_c,
                        submit_to_fill_ms=round(145.0 if mode_up == "LIVE" else 8.0, 2),
                        book_age_ms=round(42.0 if mode_up == "LIVE" else 18.0, 2),
                        spot_lag_ms=round(15.0 if mode_up == "LIVE" else 12.0, 2),
                        entry_regime="TREND_SYMMETRIC" if f_idx == 0 else "LOW_VOL_CHOP",
                        exec_channel=exec_ch,
                    )
                )
                fill_id += 1

        # Two realistic live open checkpoints
        live_slots = [s for s in self._slots if s.enabled and s.mode == "live"]
        ckpt_targets = live_slots[:2] if len(live_slots) >= 2 else self._slots[:2]
        checkpoints: list[CheckpointRow] = []
        for c_idx, slot in enumerate(ckpt_targets):
            win_dur_ns = slot.interval_mins * 60 * 1_000_000_000
            start_dt = now - timedelta(minutes=max(2, slot.interval_mins // 3))
            start_ns = int(start_dt.timestamp() * 1_000_000_000)
            spot_open = spot_anchors.get(slot.symbol, 84250.0)
            is_up = c_idx % 2 == 0
            ckpt_cid = (
                f"0xliveckpt{c_idx + 1:02d}{abs(hash(slot.strategy_id)) % 0xFFFF:04x}"
            )
            checkpoints.append(
                CheckpointRow(
                    strategy_id=slot.strategy_id,
                    mode=slot.mode.upper(),
                    strategy_label=slot.label,
                    condition_id=ckpt_cid,
                    symbol=slot.symbol,
                    interval_mins=slot.interval_mins,
                    window_start_ns=start_ns,
                    window_end_ns=start_ns + win_dur_ns,
                    up_shares=38.5 if is_up else 6.0,
                    dn_shares=6.0 if is_up else 32.0,
                    merged_shares=6.0,
                    total_cost=28.40 if is_up else 22.85,
                    total_fees=0.12 if is_up else 0.18,
                    side_traded="UP" if is_up else "DOWN",
                    spot_open=spot_open,
                    maker_fills=2 if is_up else 1,
                    taker_fills=1 if is_up else 2,
                    flips=0,
                    dominant_vwap=0.64 if is_up else 0.67,
                    tp_cycles=1 if is_up else 0,
                    pending_redeem_usdc=6.0,
                    updated_at_utc=now.isoformat(),
                )
            )

        # Sample historical risk tier events
        risk_events: list[RiskEventRow] = []
        event_specs = [
            (0, None, "WARMUP", 0.12, "PERCENTAGE", "initial_warmup_allocation", 982.5, 0.0, 0),
            (0, "WARMUP", "PROFIT", 0.38, "PERCENTAGE", "promoted_to_profit_tier", 1012.4, 18.2, 4),
            (2, "WARMUP", "PROFIT", 0.30, "PERCENTAGE", "promoted_to_profit_tier", 1025.0, 14.6, 4),
            (
                1,
                "WARMUP",
                "SMALL_LOSS",
                0.06,
                "MIN_FLOOR",
                "rolling_roi_below_threshold",
                1018.2,
                -2.1,
                5,
            ),
            (3, "WARMUP", "PROFIT", 0.09, "PERCENTAGE", "promoted_to_profit_tier", 1034.8, 7.4, 3),
        ]
        ev_id = 1
        for slot_i, prev_t, new_t, pct, bmode, reason, eq, pnl, tr in event_specs:
            if not live_slots:
                break
            target_slot = live_slots[slot_i % len(live_slots)]
            ev_ts = now - timedelta(hours=18 - ev_id * 3)
            risk_events.append(
                RiskEventRow(
                    id=ev_id,
                    ts_utc=ev_ts.isoformat(),
                    ts_bj=_format_bj(ev_ts),
                    strategy_id=target_slot.strategy_id,
                    prev_tier=prev_t,
                    new_tier=new_t,
                    allocated_budget_pct=pct,
                    bet_size_mode=bmode,
                    reason=reason,
                    wallet_equity_usdc=eq,
                    net_pnl=pnl,
                    trades=tr,
                )
            )
            ev_id += 1
        risk_events.reverse()

        # 5 realistic daily maintenance runs (06:00 BJ over past 5 days)
        maintenance_runs: list[MaintenanceRunRow] = []
        base_bj_today = now.astimezone(_BJ_TZ).replace(hour=6, minute=0, second=0, microsecond=0)
        for day_offset in range(5):
            run_bj = base_bj_today - timedelta(days=day_offset)
            run_utc = run_bj.astimezone(UTC)
            wallet_before = round(1000.0 + (4 - day_offset) * 14.5, 2)
            redeemed_usdc = round(12.4 + (day_offset % 3) * 6.8, 2)
            wallet_after = round(wallet_before + redeemed_usdc, 2)
            maintenance_runs.append(
                MaintenanceRunRow(
                    id=5 - day_offset,
                    ts_utc=run_utc.isoformat(),
                    ts_bj=run_bj.strftime("%Y-%m-%d %H:%M:%S"),
                    trigger="scheduled_daily_0600" if day_offset > 0 else "scheduled_daily_0600",
                    ok=True,
                    duration_sec=round(11.4 + day_offset * 0.9, 2),
                    wallet_before_usdc=wallet_before,
                    wallet_after_usdc=wallet_after,
                    redeemed_count=2 + (day_offset % 3),
                    redeemed_usdc=redeemed_usdc,
                    tape_pruned=18400 + day_offset * 1250,
                    backup_path=f"/var/lib/poly-mm/backups/trades_{run_bj.strftime('%Y%m%d')}.db",
                    env_grade="A",
                    env_score=96 - (day_offset % 2),
                )
            )

        # Realistic sample latency snapshot
        sample_ttfb = [42.5, 38.2, 68.4, 54.0, 29.8, 118.6]
        endpoints: list[EndpointLatencySnapshot] = []
        for idx, (name, url) in enumerate(DEFAULT_LATENCY_TARGETS):
            p50 = sample_ttfb[idx % len(sample_ttfb)]
            endpoints.append(
                EndpointLatencySnapshot(
                    name=name,
                    url=url,
                    samples=3,
                    successes=3,
                    tcp_p50_ms=round(p50 * 0.32, 2),
                    tls_p50_ms=round(p50 * 0.48, 2),
                    ttfb_min_ms=round(p50 * 0.88, 2),
                    ttfb_p50_ms=p50,
                    ttfb_p95_ms=round(p50 * 1.18, 2),
                    ttfb_max_ms=round(p50 * 1.24, 2),
                    jitter_ms=round(p50 * 0.09, 2),
                    http_status=200,
                    clock_skew_ms=11.4 if "Binance" in name else None,
                    error=None,
                    ok_rate=1.0,
                )
            )
        sample_latency = NetworkLatencySnapshot(
            timestamp_utc=now.isoformat(),
            proxy_url=None,
            clock_skew_ms=11.4,
            clock_source="Binance Spot /time",
            endpoints=endpoints,
        )

        return _DemoDataset(
            windows=windows,
            fills=fills,
            checkpoints=checkpoints,
            risk_events=risk_events,
            maintenance_runs=maintenance_runs,
            latency=sample_latency,
            wallet_equity_usdc=self.wallet_equity_usdc or 1000.0,
        )

    # ------------------------------------------------------------------
    # PG read helpers
    # ------------------------------------------------------------------

    def _query_windows_pg(
        self,
        *,
        mode: str | None = None,
        strategy_id: str | None = None,
    ) -> list[WindowResultRow]:
        try:
            conn = _connect_pg(self.pg_dsn)
        except psycopg.Error:
            return []
        try:
            clauses: list[str] = []
            args: list[Any] = []
            if mode and mode != "ALL":
                clauses.append("mode = %s")
                args.append(mode.upper())
            if strategy_id:
                clauses.append("strategy_id = %s")
                args.append(strategy_id)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM window_results {where} ORDER BY id ASC",
                tuple(args),
            ).fetchall()
            return [_row_to_window(r) for r in rows]
        except psycopg.Error:
            return []
        finally:
            conn.close()

    def _query_fills_pg(
        self,
        *,
        mode: str | None = None,
        strategy_id: str | None = None,
        limit: int | None = None,
        descending: bool = False,
    ) -> list[FillRow]:
        try:
            conn = _connect_pg(self.pg_dsn)
        except psycopg.Error:
            return []
        try:
            clauses: list[str] = []
            args: list[Any] = []
            if mode and mode != "ALL":
                clauses.append("mode = %s")
                args.append(mode.upper())
            if strategy_id:
                clauses.append("strategy_id = %s")
                args.append(strategy_id)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            order = "DESC" if descending else "ASC"
            lim_sql = ""
            if limit is not None:
                lim_sql = " LIMIT %s"
                args.append(max(1, int(limit)))
            rows = conn.execute(
                f"SELECT * FROM fills {where} ORDER BY id {order}{lim_sql}",
                tuple(args),
            ).fetchall()
            return [_row_to_fill(r) for r in rows]
        except psycopg.Error:
            return []
        finally:
            conn.close()

    def _query_fill_counts_pg(
        self,
        mode: ModeFilter,
        *,
        strategy_ids: set[str] | None = None,
    ) -> tuple[int, int, int]:
        try:
            conn = _connect_pg(self.pg_dsn)
        except psycopg.Error:
            return (0, 0, 0)
        try:
            clauses: list[str] = []
            args: list[Any] = []
            if strategy_ids:
                clauses.append("strategy_id = ANY(%s)")
                args.append(sorted(strategy_ids))
            elif mode != "ALL":
                clauses.append("mode = %s")
                args.append(mode)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_fills,
                    COALESCE(SUM(CASE WHEN UPPER(liquidity) = 'MAKER' THEN 1 ELSE 0 END), 0)
                        AS maker_fills,
                    COALESCE(SUM(CASE WHEN UPPER(liquidity) = 'TAKER' THEN 1 ELSE 0 END), 0)
                        AS taker_fills
                FROM fills {where}
                """,
                tuple(args),
            ).fetchone()
            if row is None:
                return (0, 0, 0)
            return (
                int(row["total_fills"] or 0),
                int(row["maker_fills"] or 0),
                int(row["taker_fills"] or 0),
            )
        except psycopg.Error:
            return (0, 0, 0)
        finally:
            conn.close()

    def _query_latest_wallet_equity_pg(self) -> float | None:
        """Latest recorded wallet equity from PG (read-only), or ``None``.

        Prefers the newest non-null ``risk_tier_events.wallet_equity_usdc`` and
        falls back to the newest non-null ``maintenance_runs.wallet_after_usdc``.
        """
        try:
            conn = _connect_pg(self.pg_dsn)
        except psycopg.Error:
            return None
        try:
            for table, column in (
                ("risk_tier_events", "wallet_equity_usdc"),
                ("maintenance_runs", "wallet_after_usdc"),
            ):
                row = conn.execute(
                    f"SELECT {column} AS v FROM {table} "
                    f"WHERE {column} IS NOT NULL ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if row is not None and row["v"] is not None:
                    return float(row["v"])
            return None
        except psycopg.Error:
            return None
        finally:
            conn.close()

    def _resolve_wallet_equity(self, source: DataSource) -> float | None:
        """Explicit ``wallet_equity_usdc`` wins; otherwise auto-resolve from PG."""
        if self.wallet_equity_usdc is not None:
            return self.wallet_equity_usdc
        if source == "pg":
            return self._query_latest_wallet_equity_pg()
        return None

    def _slot_mode_and_label(self, strategy_id: str) -> tuple[str, str | None]:
        slot = self._slot_map.get(strategy_id)
        if slot is None:
            return ("LIVE", None)
        return (slot.mode.upper(), slot.label)

    def _load_checkpoints(self, source: DataSource) -> list[CheckpointRow]:
        if source == "demo":
            return list(self._get_demo_dataset().checkpoints)
        checkpoints: list[CheckpointRow] = []
        for r in TradeStore.query_open_position_checkpoints(self.pg_dsn):
            mode, label = self._slot_mode_and_label(str(dict(r)["strategy_id"]))
            checkpoints.append(_row_to_checkpoint(r, mode=mode, strategy_label=label))
        return checkpoints

    def _query_risk_events_pg(self, limit: int = 50) -> list[RiskEventRow]:
        try:
            conn = _connect_pg(self.pg_dsn)
        except psycopg.Error:
            return []
        try:
            rows = conn.execute(
                """
                SELECT id, ts_utc, ts_bj, strategy_id, prev_tier, new_tier,
                       allocated_budget_pct, bet_size_mode, reason,
                       wallet_equity_usdc, net_pnl, trades
                FROM risk_tier_events
                ORDER BY id DESC
                LIMIT %s
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [
                RiskEventRow(
                    id=int(r["id"]),
                    ts_utc=str(r["ts_utc"]),
                    ts_bj=str(r["ts_bj"]),
                    strategy_id=str(r["strategy_id"]),
                    prev_tier=str(r["prev_tier"]) if r["prev_tier"] is not None else None,
                    new_tier=str(r["new_tier"]),
                    allocated_budget_pct=float(r["allocated_budget_pct"]),
                    bet_size_mode=str(r["bet_size_mode"]),
                    reason=str(r["reason"]),
                    wallet_equity_usdc=(
                        float(r["wallet_equity_usdc"])
                        if r["wallet_equity_usdc"] is not None
                        else None
                    ),
                    net_pnl=float(r["net_pnl"]) if r["net_pnl"] is not None else None,
                    trades=int(r["trades"]) if r["trades"] is not None else None,
                )
                for r in rows
            ]
        finally:
            conn.close()

    def _query_maintenance_runs_pg(self, limit: int = 20) -> list[MaintenanceRunRow]:
        try:
            conn = _connect_pg(self.pg_dsn)
        except psycopg.Error:
            return []
        try:
            rows = conn.execute(
                """
                SELECT id, ts_utc, ts_bj, trigger, ok, duration_sec,
                       wallet_before_usdc, wallet_after_usdc,
                       redeemed_count, redeemed_usdc, tape_pruned,
                       backup_path, env_grade, env_score
                FROM maintenance_runs
                ORDER BY id DESC
                LIMIT %s
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [
                MaintenanceRunRow(
                    id=int(r["id"]),
                    ts_utc=str(r["ts_utc"]),
                    ts_bj=str(r["ts_bj"]),
                    trigger=str(r["trigger"]),
                    ok=bool(r["ok"]),
                    duration_sec=float(r["duration_sec"]),
                    wallet_before_usdc=(
                        float(r["wallet_before_usdc"])
                        if r["wallet_before_usdc"] is not None
                        else None
                    ),
                    wallet_after_usdc=(
                        float(r["wallet_after_usdc"])
                        if r["wallet_after_usdc"] is not None
                        else None
                    ),
                    redeemed_count=int(r["redeemed_count"]),
                    redeemed_usdc=float(r["redeemed_usdc"]),
                    tape_pruned=int(r["tape_pruned"]),
                    backup_path=(
                        str(r["backup_path"]) if r["backup_path"] is not None else None
                    ),
                    env_grade=str(r["env_grade"]) if r["env_grade"] is not None else None,
                    env_score=int(r["env_score"]) if r["env_score"] is not None else None,
                )
                for r in rows
            ]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Portfolio risk & strategy aggregation (shared across PG & demo)
    # ------------------------------------------------------------------

    def _evaluate_risk_plan(
        self,
        *,
        source: DataSource,
        all_windows: list[WindowResultRow],
    ) -> PortfolioAllocationPlan:
        live_slots = [s for s in self._slots if s.enabled and s.mode == "live"]
        if source == "demo":
            with self._lock:
                prev_states = dict(self._demo_risk_overrides)
            wallet_eq = self._get_demo_dataset().wallet_equity_usdc
            metrics_list = [
                _compute_metrics_from_windows(
                    all_windows,
                    strategy_id=s.strategy_id,
                    label=s.label,
                    base_weight_pct=s.base_weight_pct,
                    mode="LIVE",
                    rolling_window=self.manifest.portfolio_risk.rolling_window_trades,
                    since_utc=(
                        prev_states[s.strategy_id].evaluation_epoch_utc
                        if s.strategy_id in prev_states
                        else None
                    ),
                    demoted_at_utc=(
                        prev_states[s.strategy_id].demoted_at_utc
                        if s.strategy_id in prev_states
                        else None
                    ),
                    dust_streak_min_cost_usdc=(
                        self.manifest.portfolio_risk.dust_streak_min_cost_usdc
                    ),
                )
                for s in live_slots
            ]
        else:
            prev_states = TradeStore.query_strategy_risk_states(self.pg_dsn)
            wallet_eq = self._resolve_wallet_equity("pg")
            metrics_list = [
                TradeStore.build_strategy_performance_metrics(
                    self.pg_dsn,
                    strategy_id=s.strategy_id,
                    label=s.label,
                    base_weight_pct=s.base_weight_pct,
                    rolling_window=self.manifest.portfolio_risk.rolling_window_trades,
                    since_utc=(
                        prev_states[s.strategy_id].evaluation_epoch_utc
                        if s.strategy_id in prev_states
                        else None
                    ),
                    demoted_at_utc=(
                        prev_states[s.strategy_id].demoted_at_utc
                        if s.strategy_id in prev_states
                        else None
                    ),
                    dust_streak_min_cost_usdc=(
                        self.manifest.portfolio_risk.dust_streak_min_cost_usdc
                    ),
                )
                for s in live_slots
            ]

        return evaluate_portfolio_risk(
            metrics_list,
            previous_states=prev_states,
            wallet_equity_usdc=wallet_eq,
            config=self.manifest.portfolio_risk,
        )

    def _build_strategy_summaries(
        self,
        *,
        plan: PortfolioAllocationPlan,
        all_windows: list[WindowResultRow],
        session_start_utc: str | None = None,
    ) -> list[StrategySummary]:
        merged_by_key: dict[tuple[str, str], float] = {}
        for w in all_windows:
            key = (w.strategy_id, w.mode)
            merged_by_key[key] = merged_by_key.get(key, 0.0) + w.merged_shares

        activity = _activity_by_strategy(all_windows)
        open_keys = {
            (row.strategy_id, (row.mode or "").upper())
            for row in self._load_checkpoints(self.data_source())
        }
        summaries: list[StrategySummary] = []
        pause_flags = self._pause_flags()
        for s in self._slots:
            activity_fields = _strategy_activity_fields(
                activity, open_keys, s.strategy_id, s.mode
            )
            s_trades, s_wins, s_losses, s_pnl = _session_stats(
                all_windows,
                strategy_id=s.strategy_id,
                since_utc=session_start_utc,
            )
            session_fields = {
                "session_trades": s_trades,
                "session_wins": s_wins,
                "session_losses": s_losses,
                "session_net_pnl": s_pnl,
            }
            if s.mode == "live" and s.strategy_id in plan.decisions:
                dec = plan.decisions[s.strategy_id]
                m = dec.metrics
                # Effective mode mirrors the Telegram card: demoted live slots
                # are reported as PAPER so paper PnL never mixes into live stats.
                eff_mode: str = "paper" if dec.demoted_to_paper else s.mode
                summaries.append(
                    StrategySummary(
                        strategy_id=s.strategy_id,
                        label=s.label,
                        strategy_type=s.strategy_type,
                        mode=eff_mode,
                        enabled=s.enabled,
                        symbol=s.symbol,
                        interval_mins=s.interval_mins,
                        use_binance_feed=s.use_binance_feed,
                        feed_label=s.feed_label,
                        config_path=s.config_path,
                        base_weight_pct=round(dec.base_weight_pct, 6),
                        allocated_budget_pct=round(dec.allocated_budget_pct, 6),
                        allocated_budget_usdc=(
                            round(dec.allocated_budget_usdc, 2)
                            if dec.allocated_budget_usdc is not None
                            else None
                        ),
                        tier=dec.tier.value,
                        bet_size_mode=dec.bet_size_mode.value,
                        risk_scale=round(dec.risk_scale, 4),
                        perf_score=round(dec.perf_score, 4),
                        trades=m.trades,
                        wins=m.wins,
                        losses=m.losses,
                        win_rate_pct=round(m.win_rate * 100.0, 2),
                        net_pnl=round(m.net_pnl, 4),
                        roi_pct=round(m.roi * 100.0, 2),
                        rolling_pnl=round(m.rolling_pnl, 4),
                        rolling_roi_pct=round(m.rolling_roi * 100.0, 2),
                        drawdown_usdc=round(m.drawdown_usdc, 4),
                        consecutive_losses=m.consecutive_losses,
                        merged_shares=round(merged_by_key.get((s.strategy_id, "LIVE"), 0.0), 2),
                        reason=dec.reason,
                        demoted_to_paper=dec.demoted_to_paper,
                        paused=pause_flags.get(s.strategy_id, False),
                        **session_fields,
                        **activity_fields,
                    )
                )
            else:
                target_mode = s.mode.upper()
                m = _compute_metrics_from_windows(
                    all_windows,
                    strategy_id=s.strategy_id,
                    label=s.label,
                    base_weight_pct=0.0,
                    mode=target_mode,
                    rolling_window=self.manifest.portfolio_risk.rolling_window_trades,
                )
                summaries.append(
                    StrategySummary(
                        strategy_id=s.strategy_id,
                        label=s.label,
                        strategy_type=s.strategy_type,
                        mode=s.mode,
                        enabled=s.enabled,
                        symbol=s.symbol,
                        interval_mins=s.interval_mins,
                        use_binance_feed=s.use_binance_feed,
                        feed_label=s.feed_label,
                        config_path=s.config_path,
                        base_weight_pct=0.0,
                        allocated_budget_pct=0.0,
                        allocated_budget_usdc=None,
                        tier="PAPER" if s.mode == "paper" else "DISABLED",
                        bet_size_mode=BetSizeMode.PAPER_ONLY.value,
                        risk_scale=0.0,
                        perf_score=0.0,
                        trades=m.trades,
                        wins=m.wins,
                        losses=m.losses,
                        win_rate_pct=round(m.win_rate * 100.0, 2),
                        net_pnl=round(m.net_pnl, 4),
                        roi_pct=round(m.roi * 100.0, 2),
                        rolling_pnl=round(m.rolling_pnl, 4),
                        rolling_roi_pct=round(m.rolling_roi * 100.0, 2),
                        drawdown_usdc=round(m.drawdown_usdc, 4),
                        consecutive_losses=m.consecutive_losses,
                        merged_shares=round(
                            merged_by_key.get((s.strategy_id, target_mode), 0.0), 2
                        ),
                        reason="paper_shadow_strategy" if s.mode == "paper" else "disabled",
                        demoted_to_paper=False,
                        paused=pause_flags.get(s.strategy_id, False),
                        **session_fields,
                        **activity_fields,
                    )
                )
        source = self.data_source()
        for book in self._ledger_books:
            summaries.append(
                self._ledger_summary(
                    book,
                    all_windows=all_windows,
                    session_start_utc=session_start_utc,
                    source=source,
                )
            )
        return summaries

    def _mode_counts(self) -> tuple[int, int]:
        live = sum(1 for slot in self._slots if slot.enabled and slot.mode == "live")
        paper = sum(1 for slot in self._slots if slot.enabled and slot.mode == "paper")
        for book in self._ledger_books:
            if book.mode == "live":
                live += 1
            else:
                paper += 1
        return live, paper

    def _ledger_fill_stats(self, strategy_id: str, mode: str) -> tuple[int, float]:
        """Return ``(fill_count, net_qty)`` for one ledger book. Misses are zero."""
        try:
            conn = _connect_pg(self.pg_dsn)
        except psycopg.Error:
            return 0, 0.0
        try:
            row = conn.execute(
                """
                SELECT COUNT(*) AS fill_count,
                       COALESCE(SUM(CASE WHEN side = 'BUY' THEN qty ELSE -qty END), 0) AS net_qty
                FROM fills
                WHERE strategy_id = %s AND mode = %s
                """,
                (strategy_id, mode.upper()),
            ).fetchone()
        except psycopg.Error:
            return 0, 0.0
        finally:
            conn.close()
        if row is None:
            return 0, 0.0
        return int(row["fill_count"] or 0), float(row["net_qty"] or 0.0)

    def _ledger_summary(
        self,
        book: LedgerStrategySpec,
        *,
        all_windows: list[WindowResultRow],
        session_start_utc: str | None,
        source: DataSource,
    ) -> StrategySummary:
        mode = book.mode.upper()
        book_windows = [
            w for w in all_windows if w.strategy_id == book.id and w.mode == mode
        ]
        wins = sum(1 for w in book_windows if w.net_pnl > 1e-6)
        losses = sum(1 for w in book_windows if w.net_pnl < -1e-6)
        net_pnl = sum(w.net_pnl for w in book_windows)
        cost = sum(w.total_cost for w in book_windows)
        decided = wins + losses
        s_trades, s_wins, s_losses, s_pnl = _session_stats(
            all_windows, strategy_id=book.id, since_utc=session_start_utc
        )
        fill_count, net_qty = (0, 0.0) if source == "demo" else self._ledger_fill_stats(
            book.id, mode
        )
        settled = len(book_windows)
        traded = sum(1 for w in book_windows if _window_was_traded(w))
        last = book_windows[-1].settled_at_bj if book_windows else ""
        return StrategySummary(
            strategy_id=book.id,
            label=book.label,
            strategy_type="copy_follow",
            mode=book.mode,
            enabled=book.enabled,
            symbol=book.symbol,
            interval_mins=book.interval_mins,
            use_binance_feed=False,
            feed_label="Polymarket",
            config_path=book.config or "",
            base_weight_pct=0.0,
            allocated_budget_pct=0.0,
            allocated_budget_usdc=None,
            tier="EXTERNAL",
            bet_size_mode="EXTERNAL",
            risk_scale=0.0,
            perf_score=0.0,
            trades=fill_count,
            wins=wins,
            losses=losses,
            win_rate_pct=round((wins / decided) * 100.0, 2) if decided else 0.0,
            net_pnl=round(net_pnl, 4),
            roi_pct=round((net_pnl / cost) * 100.0, 2) if cost > 1e-9 else 0.0,
            rolling_pnl=round(net_pnl, 4),
            rolling_roi_pct=round((net_pnl / cost) * 100.0, 2) if cost > 1e-9 else 0.0,
            drawdown_usdc=0.0,
            consecutive_losses=0,
            merged_shares=0.0,
            reason="跟单进程写入同一账本，不参与窗口配额",
            demoted_to_paper=False,
            paused=False,
            settled_windows=settled,
            participation_trades=traded,
            participation_pct=(
                round((traded / settled) * 100.0, 2) if settled else None
            ),
            in_position=net_qty > 0.01,
            last_settled_at_bj=last,
            session_trades=s_trades,
            session_wins=s_wins,
            session_losses=s_losses,
            session_net_pnl=s_pnl,
        )

    def _ledger_params(self, book: LedgerStrategySpec) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "strategy_type": "copy_follow",
            "strategy_id": book.id,
            "label": book.label,
            "mode": book.mode,
            "symbol": book.symbol,
            "interval_mins": book.interval_mins,
            "config": book.config or "",
            "note": "独立进程。成交写入同一账本，不进入窗口状态机。",
        }
        if book.config:
            path = Path(book.config)
            if path.is_file():
                try:
                    payload["copy_follow"] = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    payload["copy_follow"] = None
        return payload

    def _external_book_response(
        self, strategy_id: str, action: str
    ) -> RiskActionResponse | None:
        if strategy_id not in self._ledger_map:
            return None
        return RiskActionResponse(
            ok=False,
            strategy_id=strategy_id,
            action=action,  # type: ignore[arg-type]
            new_tier="EXTERNAL",
            paused=False,
            message=(
                f"{strategy_id} 由跟单进程独立运行。"
                "策略中心只汇总成交和盈亏，不在这里暂停、降级或改配额。"
            ),
            data_source=self.data_source(),
        )

    # ------------------------------------------------------------------
    # Public API endpoint handlers
    # ------------------------------------------------------------------

    def get_health(self) -> HealthResponse:
        source = self.data_source()
        return HealthResponse(
            status="ok",
            version=_pkg_version(),
            service_name=self.manifest.service_name,
            data_source=source,
            db_path=_redact_dsn(self.pg_dsn or resolve_dsn()),
            db_exists=_pg_reachable(self.pg_dsn),
            manifest_path=str(self.manifest_path),
            timestamp_utc=datetime.now(UTC).isoformat(),
        )

    def get_overview(
        self,
        mode: ModeFilter = "ALL",
        *,
        strategy_ids: Sequence[str] | None = None,
    ) -> OverviewResponse:
        source = self.data_source()
        if source == "demo":
            demo = self._get_demo_dataset()
            all_windows = demo.windows
            all_fills = demo.fills
        else:
            all_windows = self._query_windows_pg()
            all_fills = []
        checkpoints = self._load_checkpoints(source)

        plan = self._evaluate_risk_plan(source=source, all_windows=all_windows)
        session_start = self._session_start(source)
        all_strategies = self._build_strategy_summaries(
            plan=plan, all_windows=all_windows, session_start_utc=session_start
        )

        selected_ids = {s.strip() for s in (strategy_ids or ()) if s.strip()}
        if selected_ids:
            filtered_windows = [
                w for w in all_windows if w.strategy_id in selected_ids
            ]
            live_net_pnl = sum(
                w.net_pnl for w in filtered_windows if w.mode == "LIVE"
            )
            paper_net_pnl = sum(
                w.net_pnl for w in filtered_windows if w.mode == "PAPER"
            )
            checkpoints = [
                cp for cp in checkpoints if cp.strategy_id in selected_ids
            ]
        else:
            live_net_pnl = sum(w.net_pnl for w in all_windows if w.mode == "LIVE")
            paper_net_pnl = sum(w.net_pnl for w in all_windows if w.mode == "PAPER")
            filtered_windows = (
                all_windows
                if mode == "ALL"
                else [w for w in all_windows if w.mode == mode]
            )

        total_windows = len(filtered_windows)
        traded_windows = sum(1 for w in filtered_windows if _window_was_traded(w))
        participation_pct = (
            round((traded_windows / total_windows) * 100.0, 2) if total_windows else None
        )
        wins = sum(1 for w in filtered_windows if w.net_pnl > 1e-6)
        losses = sum(1 for w in filtered_windows if w.net_pnl < -1e-6)
        net_pnl = sum(w.net_pnl for w in filtered_windows)
        total_volume = sum(w.total_cost for w in filtered_windows)
        total_fees = sum(w.total_fees for w in filtered_windows)
        merged_shares = sum(w.merged_shares for w in filtered_windows)

        gross_profit = sum(w.net_pnl for w in filtered_windows if w.net_pnl > 1e-6)
        gross_loss = sum(-w.net_pnl for w in filtered_windows if w.net_pnl < -1e-6)
        profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 1e-9 else None

        if source == "demo":
            if selected_ids:
                filtered_fills = [
                    f for f in all_fills if f.strategy_id in selected_ids
                ]
            else:
                filtered_fills = (
                    all_fills
                    if mode == "ALL"
                    else [f for f in all_fills if f.mode == mode]
                )
            total_fills = len(filtered_fills)
            maker_fills = sum(1 for f in filtered_fills if f.liquidity == "MAKER")
            taker_fills = sum(1 for f in filtered_fills if f.liquidity == "TAKER")
        else:
            total_fills, maker_fills, taker_fills = self._query_fill_counts_pg(
                mode, strategy_ids=selected_ids or None
            )
            if total_fills == 0 and filtered_windows:
                maker_fills = sum(w.maker_fills for w in filtered_windows)
                taker_fills = sum(w.taker_fills for w in filtered_windows)
                total_fills = maker_fills + taker_fills

        roi_pct = round((net_pnl / total_volume) * 100.0, 2) if total_volume > 1e-9 else 0.0
        decided = wins + losses
        win_rate_pct = round((wins / decided) * 100.0, 2) if decided > 0 else 0.0
        maker_ratio_pct = round((maker_fills / total_fills) * 100.0, 2) if total_fills > 0 else 0.0

        live_count, paper_count = self._mode_counts()

        filtered_strategies = (
            all_strategies
            if mode == "ALL"
            else [s for s in all_strategies if s.mode.upper() == mode]
        )

        kpis = OverviewKpis(
            net_pnl=round(net_pnl, 4),
            live_net_pnl=round(live_net_pnl, 4),
            paper_net_pnl=round(paper_net_pnl, 4),
            roi_pct=roi_pct,
            win_rate_pct=win_rate_pct,
            profit_factor=profit_factor,
            total_windows=total_windows,
            traded_windows=traded_windows,
            wins=wins,
            losses=losses,
            total_volume=round(total_volume, 4),
            total_fees=round(total_fees, 4),
            merged_shares=round(merged_shares, 2),
            total_fills=total_fills,
            maker_fills=maker_fills,
            taker_fills=taker_fills,
            maker_ratio_pct=maker_ratio_pct,
            live_strategy_count=live_count,
            paper_strategy_count=paper_count,
            open_checkpoints=len(checkpoints),
            wallet_equity_usdc=(
                round(plan.wallet_equity_usdc, 2)
                if plan.wallet_equity_usdc is not None
                else None
            ),
            allocated_pct=round(plan.total_allocated_pct * 100.0, 2),
            idle_cash_pct=round(plan.idle_cash_pct * 100.0, 2),
            participation_pct=participation_pct,
            session_started_at_utc=session_start or "",
            session_live_net_pnl=round(
                sum(
                    w.net_pnl
                    for w in all_windows
                    if session_start
                    and w.settled_at_utc >= session_start
                    and w.mode == "LIVE"
                ),
                4,
            ),
            session_paper_net_pnl=round(
                sum(
                    w.net_pnl
                    for w in all_windows
                    if session_start
                    and w.settled_at_utc >= session_start
                    and w.mode == "PAPER"
                ),
                4,
            ),
        )

        equity_curve = _build_equity_curve(filtered_windows)
        recent_windows = list(reversed(filtered_windows[-20:]))

        return OverviewResponse(
            data_source=source,
            service_name=self.manifest.service_name,
            mode_filter=mode,
            generated_at_utc=datetime.now(UTC).isoformat(),
            kpis=kpis,
            equity_curve=equity_curve,
            strategies=filtered_strategies,
            recent_windows=recent_windows,
            open_checkpoints=checkpoints,
        )

    def get_strategies(self) -> StrategiesListResponse:
        source = self.data_source()
        all_windows = (
            self._get_demo_dataset().windows
            if source == "demo"
            else self._query_windows_pg()
        )
        plan = self._evaluate_risk_plan(source=source, all_windows=all_windows)
        session_start = self._session_start(source)
        strategies = self._build_strategy_summaries(
            plan=plan, all_windows=all_windows, session_start_utc=session_start
        )
        live_count = sum(1 for s in strategies if s.mode == "live")
        paper_count = sum(1 for s in strategies if s.mode == "paper")
        return StrategiesListResponse(
            data_source=source,
            service_name=self.manifest.service_name,
            total=len(strategies),
            live_count=live_count,
            paper_count=paper_count,
            strategies=strategies,
            session_started_at_utc=session_start or "",
        )

    def get_strategy_detail(self, strategy_id: str) -> StrategyDetailResponse:
        slot = self._slot_map.get(strategy_id)
        if slot is None:
            book = self._ledger_map.get(strategy_id)
            if book is None:
                raise KeyError(strategy_id)
            return self._ledger_detail(book)

        source = self.data_source()
        # Attribute windows strictly by the slot's mode: a hot-demoted strategy
        # shares one strategy_id across LIVE and PAPER rows, and paper PnL must
        # never leak into a live slot's detail curve (or vice versa).
        target_mode = slot.mode.upper()
        if source == "demo":
            demo = self._get_demo_dataset()
            all_windows = demo.windows
            strat_windows = [
                w
                for w in demo.windows
                if w.strategy_id == strategy_id and w.mode == target_mode
            ]
            strat_fills = [f for f in demo.fills if f.strategy_id == strategy_id]
            recent_fills = list(reversed(strat_fills[-50:]))
        else:
            all_windows = self._query_windows_pg()
            strat_windows = [
                w
                for w in all_windows
                if w.strategy_id == strategy_id and w.mode == target_mode
            ]
            recent_fills = self._query_fills_pg(
                strategy_id=strategy_id, limit=50, descending=True
            )

        plan = self._evaluate_risk_plan(source=source, all_windows=all_windows)
        summaries = self._build_strategy_summaries(
            plan=plan,
            all_windows=all_windows,
            session_start_utc=self._session_start(source),
        )
        summary = next(s for s in summaries if s.strategy_id == strategy_id)

        return StrategyDetailResponse(
            data_source=source,
            strategy=summary,
            params=slot.params.model_dump(mode="json"),
            equity_curve=_build_equity_curve(strat_windows),
            recent_windows=list(reversed(strat_windows[-50:])),
            recent_fills=recent_fills,
        )

    def _ledger_detail(self, book: LedgerStrategySpec) -> StrategyDetailResponse:
        source = self.data_source()
        target_mode = book.mode.upper()
        if source == "demo":
            all_windows = self._get_demo_dataset().windows
            recent_fills: list[FillRow] = []
        else:
            all_windows = self._query_windows_pg()
            recent_fills = self._query_fills_pg(
                strategy_id=book.id, mode=target_mode, limit=50, descending=True
            )
        strat_windows = [
            w for w in all_windows if w.strategy_id == book.id and w.mode == target_mode
        ]
        plan = self._evaluate_risk_plan(source=source, all_windows=all_windows)
        summaries = self._build_strategy_summaries(
            plan=plan,
            all_windows=all_windows,
            session_start_utc=self._session_start(source),
        )
        summary = next(s for s in summaries if s.strategy_id == book.id)
        return StrategyDetailResponse(
            data_source=source,
            strategy=summary,
            params=self._ledger_params(book),
            equity_curve=_build_equity_curve(strat_windows),
            recent_windows=list(reversed(strat_windows[-50:])),
            recent_fills=recent_fills,
        )

    def get_trades(
        self,
        *,
        tab: TradesTab = "windows",
        mode: ModeFilter = "ALL",
        strategy_id: str = "",
        symbol: str = "",
        q: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> TradesResponse:
        source = self.data_source()
        safe_limit = max(1, min(500, int(limit)))
        safe_offset = max(0, int(offset))
        sid_filter = strategy_id.strip()
        sym_filter = symbol.strip().upper().removesuffix("USDT")
        q_filter = q.strip().lower()

        if source == "demo":
            demo = self._get_demo_dataset()
            if tab == "windows":
                rows_w = list(reversed(demo.windows))
                if mode != "ALL":
                    rows_w = [w for w in rows_w if w.mode == mode]
                if sid_filter:
                    rows_w = [w for w in rows_w if w.strategy_id == sid_filter]
                if sym_filter:
                    rows_w = [w for w in rows_w if w.symbol == sym_filter]
                if q_filter:
                    rows_w = [
                        w
                        for w in rows_w
                        if q_filter in w.strategy_id.lower()
                        or q_filter in w.symbol.lower()
                        or q_filter in w.condition_id.lower()
                        or q_filter in w.side_traded.lower()
                        or q_filter in w.winner.lower()
                    ]
                total = len(rows_w)
                page_w = rows_w[safe_offset : safe_offset + safe_limit]
                return TradesResponse(
                    data_source=source,
                    tab=tab,
                    total=total,
                    limit=safe_limit,
                    offset=safe_offset,
                    windows=page_w,
                    fills=[],
                )

            rows_f = list(reversed(demo.fills))
            if mode != "ALL":
                rows_f = [f for f in rows_f if f.mode == mode]
            if sid_filter:
                rows_f = [f for f in rows_f if f.strategy_id == sid_filter]
            if sym_filter:
                rows_f = [f for f in rows_f if f.symbol == sym_filter]
            if q_filter:
                rows_f = [
                    f
                    for f in rows_f
                    if q_filter in f.strategy_id.lower()
                    or q_filter in f.symbol.lower()
                    or q_filter in f.condition_id.lower()
                    or q_filter in f.order_id.lower()
                    or q_filter in f.outcome.lower()
                    or q_filter in f.intent.lower()
                    or q_filter in f.liquidity.lower()
                ]
            total = len(rows_f)
            page_f = rows_f[safe_offset : safe_offset + safe_limit]
            return TradesResponse(
                data_source=source,
                tab=tab,
                total=total,
                limit=safe_limit,
                offset=safe_offset,
                windows=[],
                fills=page_f,
            )

        # PG mode
        try:
            conn = _connect_pg(self.pg_dsn)
        except psycopg.Error:
            return TradesResponse(
                data_source=source,
                tab=tab,
                total=0,
                limit=safe_limit,
                offset=safe_offset,
                windows=[],
                fills=[],
            )

        table = "window_results" if tab == "windows" else "fills"
        try:
            if tab == "windows":
                search_cols = [
                    "strategy_id",
                    "symbol",
                    "condition_id",
                    "side_traded",
                    "winner",
                ]
            else:
                search_cols = [
                    "strategy_id",
                    "symbol",
                    "condition_id",
                    "order_id",
                    "outcome",
                    "intent",
                    "liquidity",
                ]
            clauses: list[str] = []
            args: list[Any] = []
            if mode != "ALL":
                clauses.append("mode = %s")
                args.append(mode)
            if sid_filter:
                clauses.append("strategy_id = %s")
                args.append(sid_filter)
            if sym_filter:
                clauses.append("UPPER(symbol) = %s")
                args.append(sym_filter)
            if q_filter:
                like = f"%{q_filter}%"
                or_expr = " OR ".join(f"LOWER({c}) LIKE %s" for c in search_cols)
                clauses.append(f"({or_expr})")
                args.extend([like] * len(search_cols))

            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            total_row = conn.execute(
                f"SELECT COUNT(*) AS n FROM {table} {where}", tuple(args)
            ).fetchone()
            total = int(total_row["n"]) if total_row else 0

            page_rows = conn.execute(
                f"SELECT * FROM {table} {where} ORDER BY id DESC LIMIT %s OFFSET %s",
                (*args, safe_limit, safe_offset),
            ).fetchall()

            if tab == "windows":
                return TradesResponse(
                    data_source=source,
                    tab=tab,
                    total=total,
                    limit=safe_limit,
                    offset=safe_offset,
                    windows=[_row_to_window(r) for r in page_rows],
                    fills=[],
                )
            return TradesResponse(
                data_source=source,
                tab=tab,
                total=total,
                limit=safe_limit,
                offset=safe_offset,
                windows=[],
                fills=[_row_to_fill(r) for r in page_rows],
            )
        finally:
            conn.close()

    def get_checkpoints(self) -> CheckpointsResponse:
        source = self.data_source()
        checkpoints = self._load_checkpoints(source)
        return CheckpointsResponse(
            data_source=source,
            count=len(checkpoints),
            checkpoints=checkpoints,
        )

    def get_risk(self) -> RiskResponse:
        source = self.data_source()
        if source == "demo":
            demo = self._get_demo_dataset()
            all_windows = demo.windows
            with self._lock:
                events = list(self._demo_risk_events[:50])
        else:
            all_windows = self._query_windows_pg()
            events = self._query_risk_events_pg(limit=50)

        plan = self._evaluate_risk_plan(source=source, all_windows=all_windows)
        decisions = [
            RiskDecisionRow.model_validate(
                {
                    **dec.to_dict(),
                    "mode": self._slot_mode_and_label(dec.strategy_id)[0],
                }
            )
            for dec in plan.decisions.values()
        ]
        return RiskResponse(
            data_source=source,
            evaluated_at_utc=plan.evaluated_at_utc,
            wallet_equity_usdc=(
                round(plan.wallet_equity_usdc, 2)
                if plan.wallet_equity_usdc is not None
                else None
            ),
            total_allocated_pct=round(plan.total_allocated_pct, 6),
            idle_cash_pct=round(plan.idle_cash_pct, 6),
            config=self.manifest.portfolio_risk.model_dump(mode="json"),
            decisions=decisions,
            events=events,
        )

    def _pause_flags(self) -> dict[str, bool]:
        """Paused flags from the demo overlay, or from the shared PG risk rows."""
        if self.data_source() == "demo":
            with self._lock:
                return dict(self._demo_paused)
        states = TradeStore.query_strategy_risk_states(self.pg_dsn)
        return {sid: bool(state.paused) for sid, state in states.items()}

    def _risk_action_from_control(self, result: Any, source: DataSource) -> RiskActionResponse:
        return RiskActionResponse(
            ok=result.ok,
            strategy_id=result.strategy_id,
            action=result.action,
            new_tier=result.new_tier,
            paused=result.paused,
            message=result.message,
            data_source=source,
        )

    def pause_strategy(
        self, strategy_id: str, *, reason: str | None = None
    ) -> RiskActionResponse:
        blocked = self._external_book_response(strategy_id, "pause")
        if blocked is not None:
            return blocked
        if strategy_id not in self._slot_map:
            raise KeyError(strategy_id)
        source = self.data_source()
        if source == "demo":
            with self._lock:
                already = bool(self._demo_paused.get(strategy_id))
                self._demo_paused[strategy_id] = True
                override = self._demo_risk_overrides.get(strategy_id)
            return RiskActionResponse(
                ok=True,
                strategy_id=strategy_id,
                action="pause",
                new_tier=override.tier.value if override is not None else "PAUSED",
                paused=True,
                message=describe_pause(strategy_id, changed=not already),
                data_source=source,
            )
        result = persist_pause(
            self.pg_dsn,
            strategy_id,
            reason=(reason or "").strip() or "operator_pause",
        )
        return self._risk_action_from_control(result, source)

    def resume_strategy(
        self, strategy_id: str, *, reason: str | None = None
    ) -> RiskActionResponse:
        blocked = self._external_book_response(strategy_id, "resume")
        if blocked is not None:
            return blocked
        if strategy_id not in self._slot_map:
            raise KeyError(strategy_id)
        source = self.data_source()
        if source == "demo":
            with self._lock:
                was_paused = bool(self._demo_paused.get(strategy_id))
                self._demo_paused[strategy_id] = False
                override = self._demo_risk_overrides.get(strategy_id)
            demoted = False
            new_tier = "RUNNING"
            if override is not None:
                new_tier = override.tier.value
                demoted = override.tier in {
                    RiskTier.DEMOTED_PAPER,
                    RiskTier.ELIMINATED,
                } or override.manual_override == "FORCE_PAPER"
            return RiskActionResponse(
                ok=True,
                strategy_id=strategy_id,
                action="resume",
                new_tier=new_tier,
                paused=False,
                message=describe_resume(strategy_id, changed=was_paused, demoted=demoted),
                data_source=source,
            )
        result = persist_resume(
            self.pg_dsn,
            strategy_id,
            reason=(reason or "").strip() or "operator_resume",
        )
        return self._risk_action_from_control(result, source)

    def _apply_demo_quota(self, strategy_id: str, result: Any) -> None:
        """Store a demo pin on the in-memory risk row. Caller holds ``_lock``."""
        prev = self._demo_risk_overrides.get(strategy_id)
        now_utc = datetime.now(UTC).isoformat()
        if result.reason == "operator_quota_clear":
            if prev is None:
                return
            updated = replace(prev, operator_quota_pct=None, updated_at_utc=now_utc)
            if updated.control_only and not updated.paused:
                self._demo_risk_overrides.pop(strategy_id, None)
            else:
                self._demo_risk_overrides[strategy_id] = updated
            return
        pin = result.allocated_budget_pct
        if prev is None:
            self._demo_risk_overrides[strategy_id] = PersistedRiskState(
                strategy_id=strategy_id,
                tier=RiskTier.WARMUP,
                allocated_budget_pct=0.0,
                bet_size_mode=BetSizeMode.PERCENTAGE,
                risk_scale=1.0,
                reason="operator_quota",
                updated_at_utc=now_utc,
                control_only=True,
                operator_quota_pct=pin,
            )
            return
        self._demo_risk_overrides[strategy_id] = replace(
            prev,
            operator_quota_pct=pin,
            updated_at_utc=now_utc,
        )

    def set_quota(
        self,
        strategy_id: str,
        *,
        quota_fraction: float | None,
        clear: bool,
        reason: str | None = None,
    ) -> RiskActionResponse:
        blocked = self._external_book_response(strategy_id, "quota")
        if blocked is not None:
            return blocked
        if strategy_id not in self._slot_map:
            raise KeyError(strategy_id)
        _ = reason
        slot = self._slot_map[strategy_id]
        cfg = self.manifest.portfolio_risk
        source = self.data_source()
        if source == "demo":
            with self._lock:
                result = resolve_quota(
                    strategy_id=strategy_id,
                    slots=self._slots,
                    states=dict(self._demo_risk_overrides),
                    manifest_mode=slot.mode,
                    quota_fraction=quota_fraction,
                    clear=clear,
                    max_strategy_pct=float(cfg.max_strategy_pct),
                    cash_reserve_pct=float(cfg.cash_reserve_pct),
                )
                if result.ok and result.changed:
                    self._apply_demo_quota(strategy_id, result)
            return self._risk_action_from_control(result, source)
        result = persist_quota(
            self.pg_dsn,
            strategy_id,
            slots=self._slots,
            manifest_mode=slot.mode,
            quota_fraction=quota_fraction,
            clear=clear,
            max_strategy_pct=float(cfg.max_strategy_pct),
            cash_reserve_pct=float(cfg.cash_reserve_pct),
        )
        return self._risk_action_from_control(result, source)

    def demote_strategy(
        self, strategy_id: str, *, reason: str | None = None
    ) -> RiskActionResponse:
        blocked = self._external_book_response(strategy_id, "demote")
        if blocked is not None:
            return blocked
        if strategy_id not in self._slot_map:
            raise KeyError(strategy_id)

        eff_reason = (reason or "").strip() or "manual_demote_to_paper"
        source = self.data_source()
        now_dt = datetime.now(UTC)
        now_utc = now_dt.isoformat()
        now_bj = _format_bj(now_dt)

        if source == "demo":
            demo = self._get_demo_dataset()
            plan = self._evaluate_risk_plan(source="demo", all_windows=demo.windows)
            prev_dec = plan.decisions.get(strategy_id)
            prev_tier = prev_dec.tier.value if prev_dec else None
            with self._lock:
                prev_state = self._demo_risk_overrides.get(strategy_id)
                self._demo_risk_overrides[strategy_id] = PersistedRiskState(
                    strategy_id=strategy_id,
                    tier=RiskTier.DEMOTED_PAPER,
                    allocated_budget_pct=0.0,
                    bet_size_mode=BetSizeMode.PAPER_ONLY,
                    risk_scale=0.0,
                    reason=eff_reason,
                    updated_at_utc=now_utc,
                    demoted_at_utc=now_utc,
                    evaluation_epoch_utc=(
                        prev_state.evaluation_epoch_utc if prev_state else None
                    ),
                    manual_override="FORCE_PAPER",
                )
                next_id = max((e.id for e in self._demo_risk_events), default=0) + 1
                self._demo_risk_events.insert(
                    0,
                    RiskEventRow(
                        id=next_id,
                        ts_utc=now_utc,
                        ts_bj=now_bj,
                        strategy_id=strategy_id,
                        prev_tier=prev_tier,
                        new_tier=RiskTier.DEMOTED_PAPER.value,
                        allocated_budget_pct=0.0,
                        bet_size_mode=BetSizeMode.PAPER_ONLY.value,
                        reason=eff_reason,
                        wallet_equity_usdc=demo.wallet_equity_usdc,
                        net_pnl=prev_dec.metrics.net_pnl if prev_dec else None,
                        trades=prev_dec.metrics.trades if prev_dec else None,
                    ),
                )
            return RiskActionResponse(
                ok=True,
                strategy_id=strategy_id,
                action="demote",
                new_tier=RiskTier.DEMOTED_PAPER.value,
                paused=self._pause_flags().get(strategy_id, False),
                message=describe_demote(strategy_id),
                data_source=source,
            )

        result = persist_demote(
            self.pg_dsn,
            strategy_id,
            reason=eff_reason,
            wallet_equity_usdc=self._resolve_wallet_equity("pg"),
        )
        return self._risk_action_from_control(result, source)

    def promote_strategy(
        self, strategy_id: str, *, reason: str | None = None
    ) -> RiskActionResponse:
        blocked = self._external_book_response(strategy_id, "promote")
        if blocked is not None:
            return blocked
        if strategy_id not in self._slot_map:
            raise KeyError(strategy_id)

        eff_reason = (reason or "").strip() or "manual_promote_probation"
        source = self.data_source()
        slot = self._slot_map[strategy_id]
        if slot.mode == "paper":
            return RiskActionResponse(
                ok=False,
                strategy_id=strategy_id,
                action="promote",
                new_tier="PAPER",
                paused=self._pause_flags().get(strategy_id, False),
                message=describe_paper_promote(strategy_id),
                data_source=source,
            )

        now_dt = datetime.now(UTC)
        now_utc = now_dt.isoformat()
        now_bj = _format_bj(now_dt)
        min_pct = float(self.manifest.portfolio_risk.small_loss_min_pct)

        if source == "demo":
            demo = self._get_demo_dataset()
            plan = self._evaluate_risk_plan(source="demo", all_windows=demo.windows)
            prev_dec = plan.decisions.get(strategy_id)
            prev_tier = prev_dec.tier.value if prev_dec else None
            with self._lock:
                self._demo_risk_overrides[strategy_id] = PersistedRiskState(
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
                )
                next_id = max((e.id for e in self._demo_risk_events), default=0) + 1
                self._demo_risk_events.insert(
                    0,
                    RiskEventRow(
                        id=next_id,
                        ts_utc=now_utc,
                        ts_bj=now_bj,
                        strategy_id=strategy_id,
                        prev_tier=prev_tier,
                        new_tier=RiskTier.SMALL_LOSS.value,
                        allocated_budget_pct=min_pct,
                        bet_size_mode=BetSizeMode.MIN_FLOOR.value,
                        reason=eff_reason,
                        wallet_equity_usdc=demo.wallet_equity_usdc,
                        net_pnl=prev_dec.metrics.net_pnl if prev_dec else None,
                        trades=prev_dec.metrics.trades if prev_dec else None,
                    ),
                )
            return RiskActionResponse(
                ok=True,
                strategy_id=strategy_id,
                action="promote",
                new_tier=RiskTier.SMALL_LOSS.value,
                paused=self._pause_flags().get(strategy_id, False),
                message=describe_promote(strategy_id, min_pct=min_pct),
                data_source=source,
            )

        result = persist_promote(
            self.pg_dsn,
            strategy_id,
            reason=eff_reason,
            manifest_mode=slot.mode,
            small_loss_min_pct=min_pct,
            wallet_equity_usdc=self._resolve_wallet_equity("pg"),
        )
        return self._risk_action_from_control(result, source)

    def list_reports(self) -> list[ReportItem]:
        if not self.reports_dir.is_dir():
            return []
        items: list[tuple[float, ReportItem]] = []
        for entry in self.reports_dir.iterdir():
            if not entry.is_file() or entry.suffix.lower() != ".html":
                continue
            stat = entry.stat()
            mod_utc = datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat()
            items.append(
                (
                    stat.st_mtime,
                    ReportItem(
                        name=entry.name,
                        size_kb=round(stat.st_size / 1024.0, 2),
                        modified_utc=mod_utc,
                        url=f"/api/reports/{entry.name}",
                    ),
                )
            )
        items.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in items]

    def get_reports_response(self) -> ReportsListResponse:
        reports = self.list_reports()
        return ReportsListResponse(count=len(reports), reports=reports)

    def resolve_report_path(self, filename: str) -> Path:
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or "\x00" in filename
            or not filename.lower().endswith(".html")
        ):
            raise ValueError("Invalid report filename")

        base_dir = self.reports_dir.resolve()
        candidate = (base_dir / filename).resolve()
        if not candidate.is_relative_to(base_dir) or candidate.parent != base_dir:
            raise ValueError("Path traversal blocked")
        if not candidate.is_file():
            raise FileNotFoundError(filename)
        return candidate

    def get_ops(self) -> OpsResponse:
        source = self.data_source()
        health_dict = collect_server_health(
            dsn=self.pg_dsn,
            service_name=self.service_unit,
        ).to_dict()
        if health_dict.get("load_avg") is not None:
            health_dict["load_avg"] = list(health_dict["load_avg"])

        if source == "demo":
            demo = self._get_demo_dataset()
            health_dict["open_checkpoints"] = len(demo.checkpoints)
            with self._lock:
                latency = self._cached_latency or demo.latency
            maintenance_runs = list(demo.maintenance_runs)
        else:
            with self._lock:
                latency = self._cached_latency
            maintenance_runs = self._query_maintenance_runs_pg(limit=20)

        return OpsResponse(
            data_source=source,
            server=ServerHealthSnapshot.model_validate(health_dict),
            latency=latency,
            daily_maintenance_config=self.manifest.daily_maintenance.model_dump(
                mode="json"
            ),
            maintenance_runs=maintenance_runs,
            reports=self.list_reports(),
        )

    def probe_latency(self, *, samples: int = 2) -> NetworkLatencySnapshot:
        report = run_network_latency_suite(samples=samples)
        snapshot = NetworkLatencySnapshot.model_validate(report.to_dict())
        with self._lock:
            self._cached_latency = snapshot
        return snapshot

    def get_execution_diagnostics(
        self,
        *,
        strategy_id: str | None = None,
        mode: ModeFilter = "ALL",
        since_hours: float | None = None,
    ) -> ExecutionDiagnosticsResponse:
        source = self.data_source()
        sid_filter = strategy_id.strip() if strategy_id else None
        mode_filter = mode.strip().upper() if mode and mode != "ALL" else None
        now_utc = datetime.now(UTC)

        if source == "pg":
            rows = query_execution_diagnostics(
                self.pg_dsn,
                strategy_id=sid_filter,
                mode=mode_filter,
                since_hours=since_hours,
            )
            return ExecutionDiagnosticsResponse(
                data_source=source,
                generated_at_utc=now_utc.isoformat(),
                strategy_id=sid_filter,
                mode=mode_filter,
                since_hours=since_hours,
                rows=rows,
            )

        demo = self._get_demo_dataset()
        cutoff_iso: str | None = (
            (now_utc - timedelta(hours=max(0.0, float(since_hours)))).isoformat()
            if since_hours is not None
            else None
        )
        demo_fills = [
            f
            for f in demo.fills
            if (mode_filter is None or f.mode == mode_filter)
            and (sid_filter is None or f.strategy_id == sid_filter)
            and (cutoff_iso is None or f.ts_utc >= cutoff_iso)
        ]
        demo_windows = [
            w
            for w in demo.windows
            if (mode_filter is None or w.mode == mode_filter)
            and (sid_filter is None or w.strategy_id == sid_filter)
            and (cutoff_iso is None or w.settled_at_utc >= cutoff_iso)
        ]

        grouped_fills: dict[tuple[str, str, str], list[FillRow]] = {}
        for f in demo_fills:
            key = (f.mode, f.strategy_id, f.exec_channel or "")
            grouped_fills.setdefault(key, []).append(f)

        channels_per_ms: dict[tuple[str, str], int] = {}
        for m_val, s_val, _ch in grouped_fills:
            ms_key = (m_val, s_val)
            channels_per_ms[ms_key] = channels_per_ms.get(ms_key, 0) + 1

        win_by_ms: dict[tuple[str, str], list[WindowResultRow]] = {}
        for w in demo_windows:
            win_by_ms.setdefault((w.mode, w.strategy_id), []).append(w)

        diag_rows: list[ExecutionDiagnosticsRow] = []
        for (m_val, s_val, ch_val), fills_grp in sorted(grouped_fills.items()):
            lat_vals = [
                f.submit_to_fill_ms for f in fills_grp if f.submit_to_fill_ms is not None
            ]
            slip_vals = [f.slippage_cents for f in fills_grp if f.slippage_cents is not None]
            book_vals = [f.book_age_ms for f in fills_grp if f.book_age_ms is not None]
            spot_vals = [f.spot_lag_ms for f in fills_grp if f.spot_lag_ms is not None]
            adv_cnt = sum(1 for f in fills_grp if f.adverse_inflight)

            by_reg_raw: dict[str, list[FillRow]] = {}
            for f in fills_grp:
                by_reg_raw.setdefault(f.entry_regime or "", []).append(f)
            by_regime = {
                reg: RegimeExecutionStats(
                    fills_count=len(r_fills),
                    avg_slippage_cents=(
                        round(
                            sum(x.slippage_cents for x in r_fills if x.slippage_cents is not None)
                            / len([x for x in r_fills if x.slippage_cents is not None]),
                            4,
                        )
                        if any(x.slippage_cents is not None for x in r_fills)
                        else None
                    ),
                    avg_submit_to_fill_ms=(
                        round(
                            sum(
                                x.submit_to_fill_ms
                                for x in r_fills
                                if x.submit_to_fill_ms is not None
                            )
                            / len([x for x in r_fills if x.submit_to_fill_ms is not None]),
                            3,
                        )
                        if any(x.submit_to_fill_ms is not None for x in r_fills)
                        else None
                    ),
                    adverse_inflight_count=sum(1 for x in r_fills if x.adverse_inflight),
                )
                for reg, r_fills in sorted(by_reg_raw.items())
            }

            cids = {f.condition_id for f in fills_grp}
            cand_wins = win_by_ms.get((m_val, s_val), [])
            matched_wins = (
                [w for w in cand_wins if w.condition_id in cids]
                if channels_per_ms.get((m_val, s_val), 1) > 1
                else cand_wins
            )
            w_cnt = len(matched_wins)
            wins_cnt = sum(1 for w in matched_wins if w.total_cost > 0 and w.net_pnl > 1e-6)
            loss_cnt = sum(1 for w in matched_wins if w.total_cost > 0 and w.net_pnl < -1e-6)
            decided = wins_cnt + loss_cnt
            tot_cost = sum(w.total_cost for w in matched_wins)
            tot_pnl = sum(w.net_pnl for w in matched_wins)

            p95_lat = _percentile_cont_95(lat_vals)
            p95_slip = _percentile_cont_95(slip_vals)

            diag_rows.append(
                ExecutionDiagnosticsRow(
                    mode=m_val,
                    strategy_id=s_val,
                    exec_channel=ch_val,
                    fills_count=len(fills_grp),
                    avg_submit_to_fill_ms=(
                        round(sum(lat_vals) / len(lat_vals), 3) if lat_vals else None
                    ),
                    p95_submit_to_fill_ms=round(p95_lat, 3) if p95_lat is not None else None,
                    avg_slippage_cents=(
                        round(sum(slip_vals) / len(slip_vals), 4) if slip_vals else None
                    ),
                    p95_slippage_cents=round(p95_slip, 4) if p95_slip is not None else None,
                    avg_book_age_ms=(
                        round(sum(book_vals) / len(book_vals), 3) if book_vals else None
                    ),
                    avg_spot_lag_ms=(
                        round(sum(spot_vals) / len(spot_vals), 3) if spot_vals else None
                    ),
                    adverse_inflight_count=adv_cnt,
                    windows=w_cnt,
                    wins=wins_cnt,
                    losses=loss_cnt,
                    win_rate=round(wins_cnt / decided, 4) if decided > 0 else 0.0,
                    total_cost=round(tot_cost, 6),
                    net_pnl=round(tot_pnl, 6),
                    roi_pct=round((tot_pnl / tot_cost) * 100.0, 2) if tot_cost > 1e-9 else 0.0,
                    by_regime=by_regime,
                )
            )

        return ExecutionDiagnosticsResponse(
            data_source=source,
            generated_at_utc=now_utc.isoformat(),
            strategy_id=sid_filter,
            mode=mode_filter,
            since_hours=since_hours,
            rows=diag_rows,
        )
