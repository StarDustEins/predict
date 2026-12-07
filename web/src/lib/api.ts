import {
  applyFallbackRiskAction,
  getFallbackCheckpoints,
  getFallbackHealth,
  getFallbackLatency,
  getFallbackOps,
  getFallbackOverview,
  getFallbackRisk,
  getFallbackStrategies,
  getFallbackStrategyDetail,
  getFallbackTrades,
} from "./fallback-data";
import type {
  CheckpointRecord,
  CheckpointsResponse,
  DataSource,
  FillRecord,
  HealthResponse,
  LatencyEndpoint,
  LatencyResponse,
  MaintenanceConfig,
  MaintenanceRun,
  ModeFilter,
  OpsResponse,
  OverviewResponse,
  RiskActionResponse,
  RiskDecision,
  RiskEvent,
  RiskResponse,
  ServerInfo,
  StrategiesResponse,
  StrategyDetailResponse,
  StrategySummary,
  TearsheetReport,
  TradesResponse,
  WindowRecord,
} from "./types";

type RawRecord = Record<string, unknown>;

function asNum(value: unknown, fallback = 0): number {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return fallback;
}

function asOptNum(value: unknown): number | null {
  if (value === null || value === undefined || value === "") return null;
  const parsed = asNum(value, Number.NaN);
  return Number.isFinite(parsed) ? parsed : null;
}

function asStr(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function intervalMinsToTimeframe(mins: unknown): string {
  const n = asNum(mins, 0);
  if (n <= 0) return "";
  if (n % 60 === 0 && n >= 60) return `${n / 60}h`;
  return `${n}m`;
}

function formatUtcToBj(utc: unknown): string {
  const s = asStr(utc);
  if (!s) return "";
  const dt = new Date(s);
  if (Number.isNaN(dt.getTime())) return s;
  const bj = new Date(dt.getTime() + 8 * 3600 * 1000);
  const pad = (v: number) => String(v).padStart(2, "0");
  return `${bj.getUTCFullYear()}-${pad(bj.getUTCMonth() + 1)}-${pad(bj.getUTCDate())} ${pad(bj.getUTCHours())}:${pad(bj.getUTCMinutes())}:${pad(bj.getUTCSeconds())}`;
}

function normalizeOutcome(raw: unknown): string {
  const u = asStr(raw).toUpperCase();
  if (u === "DOWN") return "DN";
  return u;
}

function formatBetMode(rawMode: unknown, riskScale: unknown): string {
  const mode = asStr(rawMode, "PERCENTAGE");
  if (mode === "PERCENTAGE") {
    const scale = asOptNum(riskScale);
    if (scale !== null) {
      return `PERCENTAGE (${scale.toFixed(2)}x)`;
    }
  }
  return mode;
}

function adaptStrategy(raw: RawRecord): StrategySummary {
  const timeframe =
    asStr(raw.timeframe) || intervalMinsToTimeframe(raw.interval_mins);
  const symbol = asStr(raw.symbol, "BTC");
  const usesBinance =
    raw.use_binance_feed !== undefined
      ? Boolean(raw.use_binance_feed)
      : Boolean(raw.uses_binance);
  const mode = asStr(raw.mode, "LIVE").toUpperCase();
  const baseWeightRaw = asNum(raw.base_weight_pct, 0);
  const hasBackendAlloc = raw.allocated_budget_pct !== undefined;
  const baseWeightPct = hasBackendAlloc
    ? Number((baseWeightRaw * 100).toFixed(2))
    : baseWeightRaw;
  const dynamicWeightPct = hasBackendAlloc
    ? Number((asNum(raw.allocated_budget_pct, 0) * 100).toFixed(2))
    : asNum(raw.dynamic_weight_pct, 0);
  const ddRaw =
    raw.drawdown_usdc !== undefined
      ? -Math.abs(asNum(raw.drawdown_usdc, 0))
      : asNum(raw.drawdown, 0);

  return {
    strategy_id: asStr(raw.strategy_id),
    label: asStr(raw.label) || asStr(raw.strategy_id),
    strategy_class:
      asStr(raw.strategy_type) || asStr(raw.strategy_class, "pure_poly"),
    mode,
    symbol,
    timeframe,
    market: asStr(raw.market) || `${symbol} ${timeframe}`.trim(),
    feed_type: usesBinance ? "Binance BTC" : "Zero-Binance",
    uses_binance: usesBinance,
    risk_tier: asStr(raw.tier) || asStr(raw.risk_tier, "WARMUP"),
    base_weight_pct: baseWeightPct,
    dynamic_weight_pct: dynamicWeightPct,
    pool_usdc:
      raw.allocated_budget_usdc !== undefined
        ? asNum(raw.allocated_budget_usdc, 0)
        : asNum(raw.pool_usdc, 0),
    wins: asNum(raw.wins, 0),
    losses: asNum(raw.losses, 0),
    traded_windows:
      raw.trades !== undefined
        ? asNum(raw.trades, 0)
        : asNum(raw.traded_windows, 0),
    total_windows:
      raw.total_windows !== undefined
        ? asNum(raw.total_windows, 0)
        : asNum(raw.trades, 0),
    win_rate_pct: asNum(raw.win_rate_pct, 0),
    net_pnl: asNum(raw.net_pnl, 0),
    roi_pct: asNum(raw.roi_pct, 0),
    rolling_pnl: asNum(raw.rolling_pnl, 0),
    rolling_roi_pct: asNum(raw.rolling_roi_pct, 0),
    drawdown: ddRaw,
    max_drawdown:
      raw.max_drawdown !== undefined ? asNum(raw.max_drawdown, ddRaw) : ddRaw,
    consecutive_losses: asNum(raw.consecutive_losses, 0),
    merged_shares: asNum(raw.merged_shares, 0),
    total_volume:
      raw.total_volume !== undefined ? asNum(raw.total_volume, 0) : undefined,
    maker_ratio_pct:
      raw.maker_ratio_pct !== undefined
        ? asNum(raw.maker_ratio_pct, 0)
        : undefined,
    bet_mode:
      raw.bet_size_mode !== undefined
        ? formatBetMode(raw.bet_size_mode, raw.risk_scale)
        : asStr(raw.bet_mode, "PERCENTAGE"),
    reason: asStr(raw.reason),
    enabled: raw.enabled !== undefined ? Boolean(raw.enabled) : true,
    status: raw.enabled === false ? "DISABLED" : "RUNNING",
  };
}

function adaptWindow(raw: RawRecord): WindowRecord {
  const cost =
    raw.total_cost !== undefined
      ? asNum(raw.total_cost, 0)
      : asNum(raw.cost_usdc, 0);
  const netPnl = asNum(raw.net_pnl, 0);
  const makerFills = asNum(raw.maker_fills, 0);
  const takerFills = asNum(raw.taker_fills, 0);

  return {
    window_id: (raw.id ?? raw.window_id) as string | number | undefined,
    ts_utc: asStr(raw.settled_at_utc) || asStr(raw.ts_utc) || undefined,
    ts_bj:
      asStr(raw.settled_at_bj) ||
      asStr(raw.ts_bj) ||
      formatUtcToBj(raw.settled_at_utc),
    strategy_id: asStr(raw.strategy_id),
    strategy_label: asStr(raw.strategy_label) || undefined,
    mode: asStr(raw.mode, "LIVE").toUpperCase(),
    symbol: asStr(raw.symbol, "BTC"),
    timeframe:
      asStr(raw.timeframe) || intervalMinsToTimeframe(raw.interval_mins),
    condition_id: asStr(raw.condition_id),
    winner: normalizeOutcome(raw.winner) || undefined,
    up_shares: asNum(raw.up_shares, 0),
    dn_shares: asNum(raw.dn_shares, 0),
    merged_shares: asNum(raw.merged_shares, 0),
    cost_usdc: cost,
    payout_usdc:
      raw.payout !== undefined
        ? asNum(raw.payout, 0)
        : asNum(raw.payout_usdc, 0),
    fees_usdc:
      raw.total_fees !== undefined
        ? asNum(raw.total_fees, 0)
        : asNum(raw.fees_usdc, 0),
    net_pnl: netPnl,
    roi_pct:
      raw.roi_pct !== undefined
        ? asNum(raw.roi_pct, 0)
        : cost > 1e-9
          ? Number(((netPnl / cost) * 100).toFixed(2))
          : 0,
    fills_count:
      raw.fills_count !== undefined
        ? asNum(raw.fills_count, 0)
        : makerFills + takerFills,
    status: asStr(raw.status) || "SETTLED",
  };
}

function adaptFill(raw: RawRecord): FillRecord {
  return {
    fill_id: (raw.id ?? raw.fill_id) as string | number | undefined,
    order_id: asStr(raw.order_id),
    ts_utc: asStr(raw.ts_utc) || undefined,
    ts_bj: asStr(raw.ts_bj) || formatUtcToBj(raw.ts_utc),
    strategy_id: asStr(raw.strategy_id),
    strategy_label: asStr(raw.strategy_label) || undefined,
    mode: asStr(raw.mode, "LIVE").toUpperCase(),
    symbol: asStr(raw.symbol, "BTC"),
    condition_id: asStr(raw.condition_id),
    side: asStr(raw.side, "BUY").toUpperCase(),
    outcome: normalizeOutcome(raw.outcome),
    liquidity: asStr(raw.liquidity, "MAKER").toUpperCase(),
    price: asNum(raw.price, 0),
    shares: raw.qty !== undefined ? asNum(raw.qty, 0) : asNum(raw.shares, 0),
    notional_usdc:
      raw.notional !== undefined
        ? asNum(raw.notional, 0)
        : asNum(raw.notional_usdc, 0),
    fee_usdc:
      raw.fee !== undefined ? asNum(raw.fee, 0) : asNum(raw.fee_usdc, 0),
  };
}

function adaptCheckpoint(raw: RawRecord): CheckpointRecord {
  const upShares = asNum(raw.up_shares, 0);
  const dnShares = asNum(raw.dn_shares, 0);
  const domVwap = asOptNum(raw.dominant_vwap);
  const sideTraded = normalizeOutcome(raw.side_traded);

  return {
    strategy_id: asStr(raw.strategy_id),
    strategy_label: asStr(raw.strategy_label) || undefined,
    mode: asStr(raw.mode, "LIVE").toUpperCase(),
    symbol: asStr(raw.symbol, "BTC"),
    timeframe:
      asStr(raw.timeframe) || intervalMinsToTimeframe(raw.interval_mins),
    condition_id: asStr(raw.condition_id),
    up_shares: upShares,
    dn_shares: dnShares,
    merged_shares: asNum(raw.merged_shares, 0),
    up_vwap:
      raw.up_vwap !== undefined
        ? asNum(raw.up_vwap, 0)
        : domVwap !== null && (sideTraded === "UP" || upShares >= dnShares)
          ? domVwap
          : undefined,
    dn_vwap:
      raw.dn_vwap !== undefined
        ? asNum(raw.dn_vwap, 0)
        : domVwap !== null && (sideTraded === "DN" || dnShares > upShares)
          ? domVwap
          : undefined,
    cost_usdc:
      raw.total_cost !== undefined
        ? asNum(raw.total_cost, 0)
        : asNum(raw.cost_usdc, 0),
    pending_redeem_usdc: asNum(raw.pending_redeem_usdc, 0),
    updated_at_bj:
      asStr(raw.updated_at_bj) || formatUtcToBj(raw.updated_at_utc),
    expires_at_bj: asStr(raw.expires_at_bj) || undefined,
    status: asStr(raw.status) || "OPEN",
  };
}

function adaptRiskDecision(raw: RawRecord): RiskDecision {
  const hasBackendAlloc = raw.allocated_budget_pct !== undefined;
  const tier = asStr(raw.tier, "WARMUP");
  const demoted =
    Boolean(raw.demoted_to_paper) || tier === "DEMOTED_PAPER";

  return {
    strategy_id: asStr(raw.strategy_id),
    label: asStr(raw.label) || asStr(raw.strategy_id),
    mode: demoted ? "PAPER" : asStr(raw.mode, "LIVE").toUpperCase(),
    tier,
    wins: asNum(raw.wins, 0),
    losses: asNum(raw.losses, 0),
    net_pnl: asNum(raw.net_pnl, 0),
    roi_pct:
      raw.roi_pct !== undefined
        ? asNum(raw.roi_pct, 0)
        : Number((asNum(raw.roi, 0) * 100).toFixed(2)),
    rolling_pnl: asNum(raw.rolling_pnl, 0),
    rolling_roi_pct:
      raw.rolling_roi_pct !== undefined
        ? asNum(raw.rolling_roi_pct, 0)
        : Number((asNum(raw.rolling_roi, 0) * 100).toFixed(2)),
    drawdown:
      raw.drawdown_usdc !== undefined
        ? -Math.abs(asNum(raw.drawdown_usdc, 0))
        : asNum(raw.drawdown, 0),
    consecutive_losses: asNum(raw.consecutive_losses, 0),
    base_weight_pct: hasBackendAlloc
      ? Number((asNum(raw.base_weight_pct, 0) * 100).toFixed(2))
      : asNum(raw.base_weight_pct, 0),
    dynamic_weight_pct: hasBackendAlloc
      ? Number((asNum(raw.allocated_budget_pct, 0) * 100).toFixed(2))
      : asNum(raw.dynamic_weight_pct, 0),
    pool_usdc:
      raw.allocated_budget_usdc !== undefined
        ? asNum(raw.allocated_budget_usdc, 0)
        : asNum(raw.pool_usdc, 0),
    bet_mode:
      raw.bet_size_mode !== undefined
        ? formatBetMode(raw.bet_size_mode, raw.risk_scale)
        : asStr(raw.bet_mode, "PERCENTAGE"),
    reason: asStr(raw.reason),
    can_demote: !demoted,
    can_promote: demoted,
  };
}

function adaptRiskEvent(raw: RawRecord): RiskEvent {
  const hasBackendAlloc = raw.allocated_budget_pct !== undefined;
  return {
    event_id: (raw.id ?? raw.event_id) as string | number | undefined,
    ts_utc: asStr(raw.ts_utc) || undefined,
    ts_bj: asStr(raw.ts_bj) || formatUtcToBj(raw.ts_utc),
    strategy_id: asStr(raw.strategy_id),
    strategy_label: asStr(raw.strategy_label) || undefined,
    prev_tier: asStr(raw.prev_tier) || "INIT",
    new_tier: asStr(raw.new_tier, "WARMUP"),
    dynamic_weight_pct: hasBackendAlloc
      ? Number((asNum(raw.allocated_budget_pct, 0) * 100).toFixed(2))
      : asNum(raw.dynamic_weight_pct, 0),
    reason: asStr(raw.reason),
    actor: asStr(raw.actor) || undefined,
  };
}

function adaptLatency(raw: RawRecord | null | undefined): LatencyResponse {
  if (!raw) {
    return {
      timestamp_utc: new Date().toISOString(),
      proxy_url: null,
      clock_skew_ms: null,
      clock_source: null,
      endpoints: [],
    };
  }
  const endpointsRaw = Array.isArray(raw.endpoints)
    ? (raw.endpoints as RawRecord[])
    : [];
  const endpoints: LatencyEndpoint[] = endpointsRaw.map((ep) => ({
    name: asStr(ep.name),
    url: asStr(ep.url) || undefined,
    p50_ms:
      ep.ttfb_p50_ms !== undefined
        ? asOptNum(ep.ttfb_p50_ms)
        : asOptNum(ep.p50_ms),
    p95_ms:
      ep.ttfb_p95_ms !== undefined
        ? asOptNum(ep.ttfb_p95_ms)
        : asOptNum(ep.p95_ms),
    jitter_ms: asOptNum(ep.jitter_ms),
    ok_rate_pct:
      ep.ok_rate !== undefined
        ? Number((asNum(ep.ok_rate, 0) * 100).toFixed(1))
        : asNum(ep.ok_rate_pct, 0),
    http_status: (ep.http_status ?? null) as number | string | null,
    error: asStr(ep.error) || null,
  }));

  return {
    timestamp_utc: asStr(raw.timestamp_utc) || new Date().toISOString(),
    proxy_url: asStr(raw.proxy_url) || null,
    clock_skew_ms: asOptNum(raw.clock_skew_ms),
    clock_source: asStr(raw.clock_source) || null,
    endpoints,
  };
}

function adaptServer(raw: RawRecord): ServerInfo {
  const loadAvg = Array.isArray(raw.load_avg) ? raw.load_avg : [];
  const ramTotalMb = asNum(raw.ram_total_mb, 0);
  const ramAvailMb = asNum(raw.ram_avail_mb, 0);
  const ramUsedMb = Math.max(0, ramTotalMb - ramAvailMb);
  const diskTotalGb = asNum(raw.disk_total_gb, 0);
  const diskFreeGb = asNum(raw.disk_free_gb, 0);
  const diskUsedGb = Math.max(0, diskTotalGb - diskFreeGb);
  const rawSystemd = (raw.systemd ?? {}) as RawRecord;
  const memMb = asOptNum(rawSystemd.memory_mb);

  return {
    hostname: asStr(raw.hostname, "localhost"),
    os: asStr(raw.platform_summary) || asStr(raw.os, "Linux"),
    cpu_cores: asNum(raw.cpu_count ?? raw.cpu_cores, 1),
    cpu_load_1m:
      loadAvg.length > 0 ? asNum(loadAvg[0], 0) : asNum(raw.cpu_load_1m, 0),
    cpu_load_5m:
      loadAvg.length > 1
        ? asNum(loadAvg[1], 0)
        : raw.cpu_load_5m !== undefined
          ? asNum(raw.cpu_load_5m, 0)
          : undefined,
    cpu_load_15m:
      loadAvg.length > 2 ? asNum(loadAvg[2], 0) : undefined,
    ram_used_bytes:
      raw.ram_used_bytes !== undefined
        ? asNum(raw.ram_used_bytes, 0)
        : Math.round(ramUsedMb * 1024 * 1024),
    ram_total_bytes:
      raw.ram_total_bytes !== undefined
        ? asNum(raw.ram_total_bytes, 0)
        : Math.round(ramTotalMb * 1024 * 1024),
    ram_pct: asNum(raw.ram_used_pct ?? raw.ram_pct, 0),
    disk_used_bytes:
      raw.disk_used_bytes !== undefined
        ? asNum(raw.disk_used_bytes, 0)
        : Math.round(diskUsedGb * 1024 * 1024 * 1024),
    disk_total_bytes:
      raw.disk_total_bytes !== undefined
        ? asNum(raw.disk_total_bytes, 0)
        : Math.round(diskTotalGb * 1024 * 1024 * 1024),
    disk_pct: asNum(raw.disk_used_pct ?? raw.disk_pct, 0),
    nofile_soft: asNum(raw.nofile_soft, 0),
    nofile_hard: asNum(raw.nofile_hard, 0),
    sqlite: {
      db_path: asStr(raw.db_path, "—"),
      file_size_bytes: Math.round(asNum(raw.db_size_mb, 0) * 1024 * 1024),
      wal_size_bytes: Math.round(asNum(raw.db_wal_size_mb, 0) * 1024 * 1024),
      journal_mode:
        asStr(raw.db_journal_mode) ||
        (raw.db_exists ? "WAL" : "DEMO"),
      integrity:
        raw.db_integrity_ok === true
          ? "OK"
          : raw.db_integrity_ok === false
            ? "FAIL"
            : raw.db_exists
              ? "OK"
              : "DEMO",
    },
    systemd: {
      service_name: asStr(rawSystemd.unit) || asStr(rawSystemd.service_name, "poly-mm.service"),
      active_state: asStr(rawSystemd.active_state, "unavailable"),
      sub_state: asStr(rawSystemd.sub_state) || undefined,
      pid:
        rawSystemd.main_pid && asNum(rawSystemd.main_pid, 0) > 0
          ? asNum(rawSystemd.main_pid, 0)
          : null,
      memory_human:
        memMb !== null
          ? `${memMb.toFixed(1)} MB`
          : asStr(rawSystemd.memory_human) || undefined,
    },
  };
}

function adaptMaintenanceConfig(raw: RawRecord): MaintenanceConfig {
  const hour = asNum(raw.run_hour_local, 6);
  const minute = asNum(raw.run_minute_local, 0);
  const tz = asNum(raw.timezone_offset_hours, 8);
  const pad = (v: number) => String(v).padStart(2, "0");
  const schedule =
    asStr(raw.schedule_bj) ||
    `${pad(hour)}:${pad(minute)} UTC+${tz}`;

  return {
    ...raw,
    schedule_bj: schedule,
    unclaimed_redeem_sweep: Boolean(
      raw.sweep_unclaimed_redeems ?? raw.unclaimed_redeem_sweep
    ),
    portfolio_rebalance: Boolean(
      raw.rebalance_portfolio ?? raw.portfolio_rebalance
    ),
    cold_telemetry_archive: Boolean(
      raw.archive_cold_telemetry ?? raw.cold_telemetry_archive
    ),
    sqlite_backup: Boolean(raw.backup_sqlite ?? raw.sqlite_backup),
    env_audit: Boolean(raw.run_env_audit ?? raw.env_audit),
  };
}

function adaptMaintenanceRun(raw: RawRecord): MaintenanceRun {
  return {
    run_id: (raw.id ?? raw.run_id) as string | number | undefined,
    ts_bj: asStr(raw.ts_bj) || formatUtcToBj(raw.ts_utc),
    trigger: asStr(raw.trigger, "scheduled"),
    status:
      raw.status !== undefined
        ? asStr(raw.status)
        : raw.ok
          ? "OK"
          : "FAIL",
    duration_sec: asNum(raw.duration_sec, 0),
    redeemed_usdc: asNum(raw.redeemed_usdc, 0),
    env_grade: asStr(raw.env_grade) || undefined,
    env_score: asOptNum(raw.env_score) ?? undefined,
  };
}

function adaptReport(raw: RawRecord): TearsheetReport {
  return {
    name: asStr(raw.name),
    size_bytes:
      raw.size_bytes !== undefined
        ? asNum(raw.size_bytes, 0)
        : Math.round(asNum(raw.size_kb, 0) * 1024),
    modified_bj:
      asStr(raw.modified_bj) || formatUtcToBj(raw.modified_utc),
    url: asStr(raw.url) || undefined,
  };
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    cache: "no-store",
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
  }

  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  try {
    return await fetchJson<HealthResponse>("/api/health");
  } catch {
    return getFallbackHealth();
  }
}

export async function fetchOverview(
  mode: ModeFilter = "ALL"
): Promise<OverviewResponse> {
  try {
    const qs = new URLSearchParams({ mode });
    const raw = await fetchJson<RawRecord>(`/api/overview?${qs.toString()}`);
    const kpis = (raw.kpis ?? {}) as RawRecord;
    return {
      data_source: asStr(raw.data_source, "demo") as DataSource,
      service_name: asStr(raw.service_name, "poly-mm"),
      mode_filter: asStr(raw.mode_filter, mode) as ModeFilter,
      generated_at_utc: asStr(raw.generated_at_utc),
      kpis: {
        net_pnl: asNum(kpis.net_pnl, 0),
        live_net_pnl: asNum(kpis.live_net_pnl, 0),
        paper_net_pnl: asNum(kpis.paper_net_pnl, 0),
        roi_pct: asNum(kpis.roi_pct, 0),
        win_rate_pct: asNum(kpis.win_rate_pct, 0),
        profit_factor: asOptNum(kpis.profit_factor),
        total_windows: asNum(kpis.total_windows, 0),
        traded_windows: asNum(kpis.traded_windows, 0),
        wins: asNum(kpis.wins, 0),
        losses: asNum(kpis.losses, 0),
        total_volume: asNum(kpis.total_volume, 0),
        total_fees: asNum(kpis.total_fees, 0),
        merged_shares: asNum(kpis.merged_shares, 0),
        total_fills: asNum(kpis.total_fills, 0),
        maker_fills: asNum(kpis.maker_fills, 0),
        taker_fills: asNum(kpis.taker_fills, 0),
        maker_ratio_pct: asNum(kpis.maker_ratio_pct, 0),
        live_strategy_count: asNum(kpis.live_strategy_count, 0),
        paper_strategy_count: asNum(kpis.paper_strategy_count, 0),
        open_checkpoints: asNum(kpis.open_checkpoints, 0),
        wallet_equity_usdc: asNum(kpis.wallet_equity_usdc, 0),
        allocated_pct: asNum(kpis.allocated_pct, 0),
        idle_cash_pct: asNum(kpis.idle_cash_pct, 0),
      },
      equity_curve: Array.isArray(raw.equity_curve)
        ? (raw.equity_curve as OverviewResponse["equity_curve"])
        : [],
      strategies: Array.isArray(raw.strategies)
        ? (raw.strategies as RawRecord[]).map(adaptStrategy)
        : [],
      recent_windows: Array.isArray(raw.recent_windows)
        ? (raw.recent_windows as RawRecord[]).map(adaptWindow)
        : [],
      open_checkpoints: Array.isArray(raw.open_checkpoints)
        ? (raw.open_checkpoints as RawRecord[]).map(adaptCheckpoint)
        : [],
    };
  } catch {
    return getFallbackOverview(mode);
  }
}

export async function fetchStrategies(): Promise<StrategiesResponse> {
  try {
    const raw = await fetchJson<RawRecord>("/api/strategies");
    return {
      data_source: asStr(raw.data_source, "demo") as DataSource,
      service_name: asStr(raw.service_name, "poly-mm"),
      total: asNum(raw.total, 0),
      live_count: asNum(raw.live_count, 0),
      paper_count: asNum(raw.paper_count, 0),
      strategies: Array.isArray(raw.strategies)
        ? (raw.strategies as RawRecord[]).map(adaptStrategy)
        : [],
    };
  } catch {
    return getFallbackStrategies();
  }
}

export async function fetchStrategyDetail(
  strategyId: string
): Promise<StrategyDetailResponse> {
  try {
    const raw = await fetchJson<RawRecord>(
      `/api/strategies/${encodeURIComponent(strategyId)}`
    );
    return {
      data_source: asStr(raw.data_source, "demo") as DataSource,
      strategy: adaptStrategy((raw.strategy ?? {}) as RawRecord),
      params: (raw.params ?? {}) as Record<string, unknown>,
      equity_curve: Array.isArray(raw.equity_curve)
        ? (raw.equity_curve as StrategyDetailResponse["equity_curve"])
        : [],
      recent_windows: Array.isArray(raw.recent_windows)
        ? (raw.recent_windows as RawRecord[]).map(adaptWindow)
        : [],
      recent_fills: Array.isArray(raw.recent_fills)
        ? (raw.recent_fills as RawRecord[]).map(adaptFill)
        : [],
    };
  } catch {
    return getFallbackStrategyDetail(strategyId);
  }
}

export async function fetchTrades(params: {
  tab: "windows" | "fills";
  mode?: ModeFilter;
  strategy_id?: string;
  symbol?: string;
  q?: string;
  limit?: number;
  offset?: number;
}): Promise<TradesResponse> {
  try {
    const qs = new URLSearchParams();
    qs.set("tab", params.tab);
    if (params.mode) qs.set("mode", params.mode);
    if (params.strategy_id && params.strategy_id !== "ALL") {
      qs.set("strategy_id", params.strategy_id);
    }
    if (params.symbol && params.symbol !== "ALL") {
      qs.set("symbol", params.symbol);
    }
    if (params.q && params.q.trim() !== "") {
      qs.set("q", params.q.trim());
    }
    qs.set("limit", String(params.limit ?? 50));
    qs.set("offset", String(params.offset ?? 0));
    const raw = await fetchJson<RawRecord>(`/api/trades?${qs.toString()}`);
    return {
      data_source: asStr(raw.data_source, "demo") as DataSource,
      tab: (asStr(raw.tab, params.tab) as "windows" | "fills"),
      total: asNum(raw.total, 0),
      limit: asNum(raw.limit, params.limit ?? 50),
      offset: asNum(raw.offset, params.offset ?? 0),
      windows: Array.isArray(raw.windows)
        ? (raw.windows as RawRecord[]).map(adaptWindow)
        : [],
      fills: Array.isArray(raw.fills)
        ? (raw.fills as RawRecord[]).map(adaptFill)
        : [],
    };
  } catch {
    return getFallbackTrades(params);
  }
}

export async function fetchCheckpoints(): Promise<CheckpointsResponse> {
  try {
    const raw = await fetchJson<RawRecord>("/api/checkpoints");
    const list = Array.isArray(raw.checkpoints)
      ? (raw.checkpoints as RawRecord[]).map(adaptCheckpoint)
      : [];
    return {
      data_source: asStr(raw.data_source, "demo") as DataSource,
      count: asNum(raw.count, list.length),
      checkpoints: list,
    };
  } catch {
    return getFallbackCheckpoints();
  }
}

export async function fetchRisk(): Promise<RiskResponse> {
  try {
    const raw = await fetchJson<RawRecord>("/api/risk");
    const rawConfig = (raw.config ?? {}) as RawRecord;
    const intervalSec = asOptNum(rawConfig.rebalance_interval_sec);
    const rebalanceSchedule =
      asStr(rawConfig.rebalance_schedule) ||
      (intervalSec !== null
        ? intervalSec >= 60 && intervalSec % 60 === 0
          ? `Every ${intervalSec / 60}m`
          : `Every ${intervalSec}s`
        : "Every 60s");
    const totalAllocRaw = asNum(raw.total_allocated_pct, 0);
    const idleCashRaw = asNum(raw.idle_cash_pct, 0);
    const scaleTo100 = totalAllocRaw <= 1.0001 && idleCashRaw <= 1.0001;

    return {
      data_source: asStr(raw.data_source, "demo") as DataSource,
      evaluated_at_utc: asStr(raw.evaluated_at_utc),
      wallet_equity_usdc: asNum(raw.wallet_equity_usdc, 0),
      total_allocated_pct: scaleTo100
        ? Number((totalAllocRaw * 100).toFixed(2))
        : totalAllocRaw,
      idle_cash_pct: scaleTo100
        ? Number((idleCashRaw * 100).toFixed(2))
        : idleCashRaw,
      config: {
        ...rawConfig,
        rebalance_schedule: rebalanceSchedule,
      },
      decisions: Array.isArray(raw.decisions)
        ? (raw.decisions as RawRecord[]).map(adaptRiskDecision)
        : [],
      events: Array.isArray(raw.events)
        ? (raw.events as RawRecord[]).map(adaptRiskEvent)
        : [],
    };
  } catch {
    return getFallbackRisk();
  }
}

export async function demoteStrategy(
  strategyId: string,
  reason?: string
): Promise<RiskActionResponse> {
  try {
    return await fetchJson<RiskActionResponse>(
      `/api/risk/${encodeURIComponent(strategyId)}/demote`,
      {
        method: "POST",
        body: JSON.stringify(reason ? { reason } : {}),
      }
    );
  } catch {
    return applyFallbackRiskAction(strategyId, "demote", reason);
  }
}

export async function promoteStrategy(
  strategyId: string,
  reason?: string
): Promise<RiskActionResponse> {
  try {
    return await fetchJson<RiskActionResponse>(
      `/api/risk/${encodeURIComponent(strategyId)}/promote`,
      {
        method: "POST",
        body: JSON.stringify(reason ? { reason } : {}),
      }
    );
  } catch {
    return applyFallbackRiskAction(strategyId, "promote", reason);
  }
}

export async function fetchOps(): Promise<OpsResponse> {
  try {
    const raw = await fetchJson<RawRecord>("/api/ops");
    return {
      data_source: asStr(raw.data_source, "demo") as DataSource,
      server: adaptServer((raw.server ?? {}) as RawRecord),
      latency: adaptLatency(raw.latency as RawRecord | null | undefined),
      daily_maintenance_config: adaptMaintenanceConfig(
        (raw.daily_maintenance_config ?? {}) as RawRecord
      ),
      maintenance_runs: Array.isArray(raw.maintenance_runs)
        ? (raw.maintenance_runs as RawRecord[]).map(adaptMaintenanceRun)
        : [],
      reports: Array.isArray(raw.reports)
        ? (raw.reports as RawRecord[]).map(adaptReport)
        : [],
    };
  } catch {
    return getFallbackOps();
  }
}

export async function runLatencyProbe(): Promise<{
  data: LatencyResponse;
  offline: boolean;
}> {
  try {
    const raw = await fetchJson<RawRecord>("/api/ops/latency", {
      method: "POST",
    });
    return { data: adaptLatency(raw), offline: false };
  } catch {
    const base = getFallbackLatency();
    return {
      offline: true,
      data: {
        ...base,
        timestamp_utc: new Date().toISOString(),
        endpoints: base.endpoints.map((ep, idx) => ({
          ...ep,
          p50_ms:
            ep.p50_ms !== null
              ? Number((ep.p50_ms + (idx % 2 === 0 ? 1 : -1) * 0.6).toFixed(1))
              : null,
          p95_ms:
            ep.p95_ms !== null
              ? Number((ep.p95_ms + (idx % 2 === 0 ? 1 : -1) * 1.1).toFixed(1))
              : null,
        })),
      },
    };
  }
}
