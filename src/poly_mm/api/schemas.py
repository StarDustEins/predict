"""Pydantic v2 API response and request schemas for the Poly-MM v1.0 console."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DataSource = Literal["pg", "demo"]
ModeFilter = Literal["ALL", "LIVE", "PAPER"]
TradesTab = Literal["windows", "fills"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    service_name: str
    data_source: DataSource
    db_path: str | None = None
    db_exists: bool
    manifest_path: str
    timestamp_utc: str


class OverviewKpis(BaseModel):
    net_pnl: float
    live_net_pnl: float
    paper_net_pnl: float
    roi_pct: float
    win_rate_pct: float
    profit_factor: float | None = None
    total_windows: int
    traded_windows: int
    wins: int
    losses: int
    total_volume: float
    total_fees: float
    merged_shares: float
    total_fills: int
    maker_fills: int
    taker_fills: int
    maker_ratio_pct: float
    live_strategy_count: int
    paper_strategy_count: int
    open_checkpoints: int
    wallet_equity_usdc: float | None = None
    allocated_pct: float
    idle_cash_pct: float
    # Traded windows / settled windows. None when no window has been recorded.
    participation_pct: float | None = None
    # Current-session (since service boot) aggregates, scoped exactly like the
    # Telegram periodic summary card so web and TG report the same numbers.
    session_started_at_utc: str = ""
    session_live_net_pnl: float = 0.0
    session_paper_net_pnl: float = 0.0


class EquityPoint(BaseModel):
    ts_utc: str
    ts_bj: str
    label: str
    cumulative_pnl: float
    window_pnl: float
    live_pnl: float
    paper_pnl: float
    drawdown: float


class StrategySummary(BaseModel):
    strategy_id: str
    label: str
    strategy_type: str
    mode: str
    enabled: bool
    symbol: str
    interval_mins: int
    use_binance_feed: bool
    feed_label: str
    config_path: str
    base_weight_pct: float
    allocated_budget_pct: float
    allocated_budget_usdc: float | None = None
    tier: str
    bet_size_mode: str
    risk_scale: float
    perf_score: float
    trades: int
    wins: int
    losses: int
    win_rate_pct: float
    net_pnl: float
    roi_pct: float
    rolling_pnl: float
    rolling_roi_pct: float
    drawdown_usdc: float
    consecutive_losses: int
    merged_shares: float
    reason: str
    demoted_to_paper: bool
    paused: bool = False
    # Lifetime settled windows for this slot's current mode, including flats.
    settled_windows: int = 0
    # Subset of settled_windows with cost or non-zero PnL. Independent of `trades`,
    # which can be scoped to the risk-evaluation epoch.
    participation_trades: int = 0
    participation_pct: float | None = None
    in_position: bool = False
    last_settled_at_bj: str = ""
    # Current-session stats (since the service boot marker), matching the TG
    # summary card scope: settled windows across ALL modes for this strategy
    # since service start, regardless of the risk-evaluation epoch above.
    session_trades: int = 0
    session_wins: int = 0
    session_losses: int = 0
    session_net_pnl: float = 0.0


class WindowResultRow(BaseModel):
    id: int
    settled_at_utc: str
    settled_at_bj: str
    mode: str
    strategy_id: str
    symbol: str
    interval_mins: int
    condition_id: str
    winner: str
    resolution_source: str
    side_traded: str
    spot_open: float | None = None
    spot_close: float | None = None
    up_shares: float
    dn_shares: float
    merged_shares: float
    total_cost: float
    total_fees: float
    payout: float
    net_pnl: float
    cumulative_pnl: float
    maker_fills: int
    taker_fills: int
    flips: int


class FillRow(BaseModel):
    id: int
    ts_utc: str
    ts_bj: str
    mode: str
    strategy_id: str
    symbol: str
    interval_mins: int
    condition_id: str
    order_id: str
    outcome: str
    side: str
    intent: str
    liquidity: str
    qty: float
    price: float
    notional: float
    fee: float
    adverse_inflight: bool
    spot_mid: float | None = None
    signal_ask: float | None = None
    limit_price: float | None = None
    slippage_cents: float | None = None
    submit_to_fill_ms: float | None = None
    book_age_ms: float | None = None
    spot_lag_ms: float | None = None
    entry_regime: str = ""
    exec_channel: str = ""


class RegimeExecutionStats(BaseModel):
    fills_count: int
    avg_slippage_cents: float | None = None
    avg_submit_to_fill_ms: float | None = None
    adverse_inflight_count: int = 0


class ExecutionDiagnosticsRow(BaseModel):
    mode: str
    strategy_id: str
    exec_channel: str
    fills_count: int
    avg_submit_to_fill_ms: float | None = None
    p95_submit_to_fill_ms: float | None = None
    avg_slippage_cents: float | None = None
    p95_slippage_cents: float | None = None
    avg_book_age_ms: float | None = None
    avg_spot_lag_ms: float | None = None
    adverse_inflight_count: int = 0
    windows: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = 0.0
    total_cost: float = 0.0
    net_pnl: float = 0.0
    roi_pct: float = 0.0
    by_regime: dict[str, RegimeExecutionStats] = Field(default_factory=dict)


class ExecutionDiagnosticsResponse(BaseModel):
    data_source: DataSource
    generated_at_utc: str
    strategy_id: str | None = None
    mode: str | None = None
    since_hours: float | None = None
    rows: list[ExecutionDiagnosticsRow]


class CheckpointRow(BaseModel):
    strategy_id: str
    mode: str = "LIVE"
    strategy_label: str | None = None
    condition_id: str
    symbol: str
    interval_mins: int
    window_start_ns: int
    window_end_ns: int
    up_shares: float
    dn_shares: float
    merged_shares: float
    total_cost: float
    total_fees: float
    side_traded: str
    spot_open: float | None = None
    maker_fills: int
    taker_fills: int
    flips: int
    dominant_vwap: float | None = None
    tp_cycles: int
    pending_redeem_usdc: float
    updated_at_utc: str


class OverviewResponse(BaseModel):
    data_source: DataSource
    service_name: str
    mode_filter: ModeFilter
    generated_at_utc: str
    kpis: OverviewKpis
    equity_curve: list[EquityPoint]
    strategies: list[StrategySummary]
    recent_windows: list[WindowResultRow]
    open_checkpoints: list[CheckpointRow]


class StrategiesListResponse(BaseModel):
    data_source: DataSource
    service_name: str
    total: int
    live_count: int
    paper_count: int
    strategies: list[StrategySummary]
    # Persisted service-boot marker backing the per-strategy session_* stats.
    session_started_at_utc: str = ""


class StrategyDetailResponse(BaseModel):
    data_source: DataSource
    strategy: StrategySummary
    params: dict[str, Any]
    equity_curve: list[EquityPoint]
    recent_windows: list[WindowResultRow]
    recent_fills: list[FillRow]


class TradesResponse(BaseModel):
    data_source: DataSource
    tab: TradesTab
    total: int
    limit: int
    offset: int
    windows: list[WindowResultRow]
    fills: list[FillRow]


class CheckpointsResponse(BaseModel):
    data_source: DataSource
    count: int
    checkpoints: list[CheckpointRow]


class KlinePoint(BaseModel):
    """One Binance OHLCV candle (``t`` = open time, epoch milliseconds UTC)."""

    t: int
    o: float
    h: float
    l: float
    c: float
    v: float


class BtcKlinesResponse(BaseModel):
    symbol: str
    interval: str
    # "binance" when served live from Binance REST; "unavailable" when empty.
    data_source: str
    points: list[KlinePoint]


class RiskDecisionRow(BaseModel):
    strategy_id: str
    label: str
    mode: str = "LIVE"
    previous_tier: str | None = None
    tier: str
    base_weight_pct: float
    allocated_budget_pct: float
    allocated_budget_usdc: float | None = None
    bet_size_mode: str
    risk_scale: float
    force_min_bet: bool
    demoted_to_paper: bool
    perf_score: float
    reason: str
    changed: bool
    demoted_at_utc: str | None = None
    evaluation_epoch_utc: str | None = None
    manual_override: str | None = None
    operator_quota_pct: float | None = None
    trades: int
    wins: int
    losses: int
    net_pnl: float
    roi: float
    rolling_pnl: float
    rolling_roi: float
    drawdown_usdc: float
    consecutive_losses: int


class RiskEventRow(BaseModel):
    id: int
    ts_utc: str
    ts_bj: str
    strategy_id: str
    prev_tier: str | None = None
    new_tier: str
    allocated_budget_pct: float
    bet_size_mode: str
    reason: str
    wallet_equity_usdc: float | None = None
    net_pnl: float | None = None
    trades: int | None = None


class RiskResponse(BaseModel):
    data_source: DataSource
    evaluated_at_utc: str
    wallet_equity_usdc: float | None = None
    total_allocated_pct: float
    idle_cash_pct: float
    config: dict[str, Any]
    decisions: list[RiskDecisionRow]
    events: list[RiskEventRow]


class RiskActionRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=240)


class QuotaActionRequest(BaseModel):
    """Human percent points (``16`` means 16%). ``clear`` restores the allocator."""

    quota_percent: float | str | None = None
    clear: bool = False
    reason: str | None = Field(default=None, max_length=240)


class RiskActionResponse(BaseModel):
    ok: bool = True
    strategy_id: str
    action: Literal["demote", "promote", "pause", "resume", "quota"]
    new_tier: str
    paused: bool = False
    message: str
    data_source: DataSource


class SystemdStatusSnapshot(BaseModel):
    available: bool
    unit: str
    active_state: str
    sub_state: str
    main_pid: int
    n_restarts: int
    memory_mb: float | None = None
    memory_high_mb: float | None = None
    memory_max_mb: float | None = None
    limit_nofile_soft: int | None = None
    environment_file: str | None = None
    recent_error_count: int


class ServerHealthSnapshot(BaseModel):
    timestamp_utc: str
    hostname: str
    platform_summary: str
    cpu_count: int
    load_avg: list[float] | None = None
    ram_total_mb: float | None = None
    ram_avail_mb: float | None = None
    ram_used_pct: float | None = None
    disk_path: str
    disk_total_gb: float
    disk_free_gb: float
    disk_used_pct: float
    nofile_soft: int
    nofile_hard: int
    db_path: str | None = None
    db_exists: bool
    db_size_mb: float
    db_wal_size_mb: float
    db_journal_mode: str | None = None
    db_integrity_ok: bool | None = None
    open_checkpoints: int
    systemd: SystemdStatusSnapshot


class EndpointLatencySnapshot(BaseModel):
    name: str
    url: str
    samples: int
    successes: int
    tcp_p50_ms: float | None = None
    tls_p50_ms: float | None = None
    ttfb_min_ms: float | None = None
    ttfb_p50_ms: float | None = None
    ttfb_p95_ms: float | None = None
    ttfb_max_ms: float | None = None
    jitter_ms: float | None = None
    http_status: int | None = None
    clock_skew_ms: float | None = None
    error: str | None = None
    ok_rate: float


class NetworkLatencySnapshot(BaseModel):
    timestamp_utc: str
    proxy_url: str | None = None
    clock_skew_ms: float | None = None
    clock_source: str | None = None
    endpoints: list[EndpointLatencySnapshot]


class MaintenanceRunRow(BaseModel):
    id: int
    ts_utc: str
    ts_bj: str
    trigger: str
    ok: bool
    duration_sec: float
    wallet_before_usdc: float | None = None
    wallet_after_usdc: float | None = None
    redeemed_count: int
    redeemed_usdc: float
    tape_pruned: int
    backup_path: str | None = None
    env_grade: str | None = None
    env_score: int | None = None


class ReportItem(BaseModel):
    name: str
    size_kb: float
    modified_utc: str
    url: str


class ReportsListResponse(BaseModel):
    count: int
    reports: list[ReportItem]


class OpsResponse(BaseModel):
    data_source: DataSource
    server: ServerHealthSnapshot
    latency: NetworkLatencySnapshot | None = None
    daily_maintenance_config: dict[str, Any]
    maintenance_runs: list[MaintenanceRunRow]
    reports: list[ReportItem]
