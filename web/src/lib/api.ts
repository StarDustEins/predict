import {
  getFallbackBtcKlines,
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
  BtcKlinesResponse,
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

/* -------------------------------------------------------------------------- */
/*  Errors & connectivity tracking                                            */
/* -------------------------------------------------------------------------- */

/**
 * Error raised for every failed API call. `status === 0` means the request never
 * reached an HTTP server (network failure); `unreachable` is also true when the
 * Next.js proxy route reports that FastAPI itself is down (HTTP 502).
 */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly unreachable: boolean;

  constructor(status: number, detail: string, unreachable = false) {
    super(
      status === 0
        ? `Network error: ${detail}`
        : unreachable
          ? `FastAPI unreachable (HTTP ${status}): ${detail}`
          : `HTTP ${status}: ${detail}`
    );
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.unreachable = unreachable || status === 0;
  }
}

export function describeApiError(err: unknown): string {
  if (err instanceof Error) return err.message;
  if (typeof err === "string") return err;
  return "Unknown API error";
}

export type ApiStatusEvent =
  | { kind: "online"; dataSource: DataSource }
  | { kind: "offline"; error: string };

type ApiStatusListener = (event: ApiStatusEvent) => void;

let lastDataSource: DataSource | null = null;
const statusListeners = new Set<ApiStatusListener>();

/** Data source of the most recent read: `"offline"` once a read fell back to preview data. */
export function getLastDataSource(): DataSource | null {
  return lastDataSource;
}

export function subscribeApiStatus(listener: ApiStatusListener): () => void {
  statusListeners.add(listener);
  return () => {
    statusListeners.delete(listener);
  };
}

function emitStatus(event: ApiStatusEvent): void {
  statusListeners.forEach((listener) => {
    try {
      listener(event);
    } catch {
      // Listener failures must never break data loading.
    }
  });
}

function markOnline(dataSource: DataSource): void {
  lastDataSource = dataSource;
  emitStatus({ kind: "online", dataSource });
}

function markOffline(err: unknown): void {
  lastDataSource = "offline";
  emitStatus({ kind: "offline", error: describeApiError(err) });
}

/**
 * Read-only queries degrade to bundled preview data so the console stays
 * navigable, but every fallback is reported (data source -> "offline" plus the
 * underlying error) so the shell can warn the operator.
 */
async function readOrFallback<T extends { data_source: DataSource }>(
  load: () => Promise<T>,
  fallback: () => T
): Promise<T> {
  try {
    const result = await load();
    markOnline(result.data_source);
    return result;
  } catch (err) {
    markOffline(err);
    return fallback();
  }
}

/** Last strategy roster seen from the API, used to enrich sparse payloads. */
const strategyCache = new Map<string, StrategySummary>();

function rememberStrategies(list: StrategySummary[]): void {
  for (const s of list) {
    if (s.strategy_id) strategyCache.set(s.strategy_id, s);
  }
}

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
      raw.settled_windows !== undefined
        ? asNum(raw.settled_windows, 0)
        : raw.total_windows !== undefined
          ? asNum(raw.total_windows, 0)
          : undefined,
    settled_windows:
      raw.settled_windows !== undefined
        ? asNum(raw.settled_windows, 0)
        : undefined,
    participation_trades:
      raw.participation_trades !== undefined
        ? asNum(raw.participation_trades, 0)
        : undefined,
    participation_pct:
      raw.participation_pct !== undefined
        ? asOptNum(raw.participation_pct)
        : undefined,
    in_position:
      raw.in_position !== undefined ? Boolean(raw.in_position) : undefined,
    paused: raw.paused !== undefined ? Boolean(raw.paused) : undefined,
    last_settled_at_bj:
      raw.last_settled_at_bj !== undefined
        ? asStr(raw.last_settled_at_bj)
        : undefined,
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
    session_trades:
      raw.session_trades !== undefined ? asNum(raw.session_trades, 0) : undefined,
    session_wins:
      raw.session_wins !== undefined ? asNum(raw.session_wins, 0) : undefined,
    session_losses:
      raw.session_losses !== undefined ? asNum(raw.session_losses, 0) : undefined,
    session_net_pnl:
      raw.session_net_pnl !== undefined ? asNum(raw.session_net_pnl, 0) : undefined,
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
    intent: asStr(raw.intent) || undefined,
    liquidity: asStr(raw.liquidity, "MAKER").toUpperCase(),
    price: asNum(raw.price, 0),
    shares: raw.qty !== undefined ? asNum(raw.qty, 0) : asNum(raw.shares, 0),
    notional_usdc:
      raw.notional !== undefined
        ? asNum(raw.notional, 0)
        : asNum(raw.notional_usdc, 0),
    fee_usdc:
      raw.fee !== undefined ? asNum(raw.fee, 0) : asNum(raw.fee_usdc, 0),
    spot_mid: asOptNum(raw.spot_mid),
  };
}

function adaptCheckpoint(raw: RawRecord): CheckpointRecord {
  const upShares = asNum(raw.up_shares, 0);
  const dnShares = asNum(raw.dn_shares, 0);
  const domVwap = asOptNum(raw.dominant_vwap);
  const sideTraded = normalizeOutcome(raw.side_traded);
  const strategyId = asStr(raw.strategy_id);
  const known = strategyCache.get(strategyId);
  // Prefer the backend payload; fall back to the strategy roster, and only then
  // to LIVE (position checkpoints are persisted by live execution slots).
  const mode = (
    asStr(raw.mode) ||
    asStr(raw.slot_mode) ||
    known?.mode ||
    "LIVE"
  ).toUpperCase();
  const strategyLabel =
    asStr(raw.strategy_label) || asStr(raw.label) || known?.label || undefined;

  return {
    strategy_id: strategyId,
    strategy_label: strategyLabel,
    mode,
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
  const tier = asStr(raw.tier, "WARMUP").toUpperCase();
  const demoted =
    Boolean(raw.demoted_to_paper) || tier === "DEMOTED_PAPER";
  // Risk decisions are only emitted for LIVE manifest slots; honour an explicit
  // slot mode when the backend provides one.
  const slotMode = (
    asStr(raw.slot_mode) ||
    asStr(raw.mode) ||
    "LIVE"
  ).toUpperCase();
  const manualOverride = asStr(raw.manual_override).toUpperCase() || null;

  return {
    strategy_id: asStr(raw.strategy_id),
    label: asStr(raw.label) || asStr(raw.strategy_id),
    mode: demoted ? "PAPER" : slotMode,
    slot_mode: slotMode,
    tier,
    previous_tier: asStr(raw.previous_tier) || null,
    demoted,
    manual_override: manualOverride,
    perf_score: asOptNum(raw.perf_score),
    demoted_at_utc: asStr(raw.demoted_at_utc) || null,
    evaluation_epoch_utc: asStr(raw.evaluation_epoch_utc) || null,
    trades: raw.trades !== undefined ? asNum(raw.trades, 0) : undefined,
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
    // Never offer Demote on PAPER shadow slots; Promote only for demoted slots.
    can_demote: slotMode === "LIVE" && !demoted,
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

function adaptLatency(
  raw: RawRecord | null | undefined
): LatencyResponse | null {
  if (!raw || typeof raw !== "object") return null;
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
    open_checkpoints:
      raw.open_checkpoints !== undefined
        ? asNum(raw.open_checkpoints, 0)
        : undefined,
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
      started_at: asStr(rawSystemd.started_at) || undefined,
      available:
        rawSystemd.available !== undefined
          ? Boolean(rawSystemd.available)
          : undefined,
      n_restarts:
        rawSystemd.n_restarts !== undefined
          ? asNum(rawSystemd.n_restarts, 0)
          : undefined,
      recent_error_count:
        rawSystemd.recent_error_count !== undefined
          ? asNum(rawSystemd.recent_error_count, 0)
          : undefined,
      memory_mb: memMb,
      memory_high_mb: asOptNum(rawSystemd.memory_high_mb),
      memory_max_mb: asOptNum(rawSystemd.memory_max_mb),
      limit_nofile_soft: asOptNum(rawSystemd.limit_nofile_soft),
      environment_file: asStr(rawSystemd.environment_file) || null,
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
    redeemed_count:
      raw.redeemed_count !== undefined
        ? asNum(raw.redeemed_count, 0)
        : undefined,
    tape_pruned:
      raw.tape_pruned !== undefined ? asNum(raw.tape_pruned, 0) : undefined,
    wallet_before_usdc: asOptNum(raw.wallet_before_usdc),
    wallet_after_usdc: asOptNum(raw.wallet_after_usdc),
    backup_path: asStr(raw.backup_path) || null,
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

function extractErrorDetail(
  text: string,
  fallback: string
): { detail: string; unreachable: boolean } {
  if (!text) return { detail: fallback, unreachable: false };
  try {
    const body = JSON.parse(text) as unknown;
    if (body && typeof body === "object") {
      const rec = body as RawRecord;
      const unreachable = rec.error === "upstream_unreachable";
      const d = rec.detail;
      if (typeof d === "string" && d) return { detail: d, unreachable };
      if (d !== undefined && d !== null) {
        return { detail: JSON.stringify(d), unreachable };
      }
      if (typeof rec.error === "string" && rec.error) {
        return { detail: rec.error, unreachable };
      }
    }
  } catch {
    // Non-JSON error body: fall through to the raw text.
  }
  return { detail: text.slice(0, 300), unreachable: false };
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, {
      ...init,
      cache: "no-store",
      headers: {
        Accept: "application/json",
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
        ...(init?.headers ?? {}),
      },
    });
  } catch (err) {
    throw new ApiError(
      0,
      err instanceof Error ? err.message : "Failed to reach the API"
    );
  }

  if (!res.ok) {
    const text = await res.text().catch(() => "");
    const { detail, unreachable } = extractErrorDetail(
      text,
      res.statusText || "Request failed"
    );
    throw new ApiError(res.status, detail, unreachable);
  }

  try {
    return (await res.json()) as T;
  } catch {
    throw new ApiError(res.status, "Invalid JSON payload returned by the API");
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  return readOrFallback<HealthResponse>(
    () => fetchJson<HealthResponse>("/api/health"),
    getFallbackHealth
  );
}

export async function fetchOverview(
  mode: ModeFilter = "ALL",
  strategyIds?: string[]
): Promise<OverviewResponse> {
  return readOrFallback<OverviewResponse>(
    async () => {
      const qs = new URLSearchParams({ mode });
      if (strategyIds && strategyIds.length > 0) {
        qs.set("strategy_ids", strategyIds.join(","));
      }
      const raw = await fetchJson<RawRecord>(`/api/overview?${qs.toString()}`);
      const kpis = (raw.kpis ?? {}) as RawRecord;
      const strategies = Array.isArray(raw.strategies)
        ? (raw.strategies as RawRecord[]).map(adaptStrategy)
        : [];
      rememberStrategies(strategies);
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
          session_started_at_utc: asStr(kpis.session_started_at_utc),
          session_live_net_pnl: asNum(kpis.session_live_net_pnl, 0),
          session_paper_net_pnl: asNum(kpis.session_paper_net_pnl, 0),
          participation_pct:
            kpis.participation_pct !== undefined
              ? asOptNum(kpis.participation_pct)
              : asNum(kpis.total_windows, 0) > 0
                ? Number(
                    (
                      (asNum(kpis.traded_windows, 0) /
                        asNum(kpis.total_windows, 1)) *
                      100
                    ).toFixed(2)
                  )
                : null,
        },
        equity_curve: Array.isArray(raw.equity_curve)
          ? (raw.equity_curve as OverviewResponse["equity_curve"])
          : [],
        strategies,
        recent_windows: Array.isArray(raw.recent_windows)
          ? (raw.recent_windows as RawRecord[]).map(adaptWindow)
          : [],
        open_checkpoints: Array.isArray(raw.open_checkpoints)
          ? (raw.open_checkpoints as RawRecord[]).map(adaptCheckpoint)
          : [],
      };
    },
    () => getFallbackOverview(mode, strategyIds)
  );
}

export async function fetchStrategies(): Promise<StrategiesResponse> {
  return readOrFallback<StrategiesResponse>(async () => {
    const raw = await fetchJson<RawRecord>("/api/strategies");
    const strategies = Array.isArray(raw.strategies)
      ? (raw.strategies as RawRecord[]).map(adaptStrategy)
      : [];
    rememberStrategies(strategies);
    return {
      data_source: asStr(raw.data_source, "demo") as DataSource,
      service_name: asStr(raw.service_name, "poly-mm"),
      total: asNum(raw.total, strategies.length),
      live_count: asNum(raw.live_count, 0),
      paper_count: asNum(raw.paper_count, 0),
      session_started_at_utc: asStr(raw.session_started_at_utc),
      strategies,
    };
  }, getFallbackStrategies);
}

export async function fetchStrategyDetail(
  strategyId: string
): Promise<StrategyDetailResponse> {
  return readOrFallback<StrategyDetailResponse>(
    async () => {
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
    },
    () => getFallbackStrategyDetail(strategyId)
  );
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
  return readOrFallback<TradesResponse>(
    async () => {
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
        tab: asStr(raw.tab, params.tab) as "windows" | "fills",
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
    },
    () => getFallbackTrades(params)
  );
}

export async function fetchCheckpoints(): Promise<CheckpointsResponse> {
  return readOrFallback<CheckpointsResponse>(async () => {
    const raw = await fetchJson<RawRecord>("/api/checkpoints");
    const list = Array.isArray(raw.checkpoints)
      ? (raw.checkpoints as RawRecord[]).map(adaptCheckpoint)
      : [];
    return {
      data_source: asStr(raw.data_source, "demo") as DataSource,
      count: asNum(raw.count, list.length),
      checkpoints: list,
    };
  }, getFallbackCheckpoints);
}

/** Backend percentages arrive as fractions (0.30); normalize to percent (30). */
function fractionToPct(value: number | null): number | null {
  if (value === null) return null;
  return value <= 1.0001 ? Number((value * 100).toFixed(2)) : value;
}

export async function fetchRisk(): Promise<RiskResponse> {
  return readOrFallback<RiskResponse>(async () => {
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
    const idleCashPct = scaleTo100
      ? Number((idleCashRaw * 100).toFixed(2))
      : idleCashRaw;
    const walletEquity = asOptNum(raw.wallet_equity_usdc);
    const upgradesRatchet =
      typeof rawConfig.upgrades_only_at_daily_maintenance === "boolean"
        ? rawConfig.upgrades_only_at_daily_maintenance
        : null;

    return {
      data_source: asStr(raw.data_source, "demo") as DataSource,
      evaluated_at_utc: asStr(raw.evaluated_at_utc),
      wallet_equity_usdc: walletEquity,
      total_allocated_pct: scaleTo100
        ? Number((totalAllocRaw * 100).toFixed(2))
        : totalAllocRaw,
      idle_cash_pct: idleCashPct,
      idle_cash_usdc:
        walletEquity !== null
          ? Number(((walletEquity * idleCashPct) / 100).toFixed(2))
          : null,
      cash_reserve_pct: fractionToPct(asOptNum(rawConfig.cash_reserve_pct)),
      upgrades_only_at_daily_maintenance: upgradesRatchet,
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
  }, getFallbackRisk);
}

/**
 * Risk mutations are never simulated: any HTTP or network failure is thrown as
 * an `ApiError` so the operator sees a real error instead of a fake confirmation.
 */
async function postRiskAction(
  strategyId: string,
  action: "demote" | "promote",
  reason?: string
): Promise<RiskActionResponse> {
  const raw = await fetchJson<RawRecord>(
    `/api/risk/${encodeURIComponent(strategyId)}/${action}`,
    {
      method: "POST",
      body: JSON.stringify(reason ? { reason } : {}),
    }
  );
  if (!raw || typeof raw !== "object") {
    throw new ApiError(200, `Empty ${action} response from the API`);
  }
  return {
    ok: raw.ok !== false,
    strategy_id: asStr(raw.strategy_id, strategyId),
    action: asStr(raw.action, action),
    new_tier: asStr(raw.new_tier, "UNKNOWN"),
    paused: raw.paused !== undefined ? Boolean(raw.paused) : undefined,
    message: asStr(raw.message),
    data_source: asStr(raw.data_source, "demo") as DataSource,
  };
}

async function postStrategyControl(
  strategyId: string,
  action: "pause" | "resume"
): Promise<RiskActionResponse> {
  const raw = await fetchJson<RawRecord>(
    `/api/strategies/${encodeURIComponent(strategyId)}/${action}`,
    {
      method: "POST",
      body: JSON.stringify({}),
    }
  );
  if (!raw || typeof raw !== "object") {
    throw new ApiError(200, `Empty ${action} response from the API`);
  }
  return {
    ok: raw.ok !== false,
    strategy_id: asStr(raw.strategy_id, strategyId),
    action: asStr(raw.action, action),
    new_tier: asStr(raw.new_tier, "UNKNOWN"),
    paused: raw.paused !== undefined ? Boolean(raw.paused) : undefined,
    message: asStr(raw.message),
    data_source: asStr(raw.data_source, "demo") as DataSource,
  };
}

export async function pauseStrategy(
  strategyId: string
): Promise<RiskActionResponse> {
  return postStrategyControl(strategyId, "pause");
}

export async function resumeStrategy(
  strategyId: string
): Promise<RiskActionResponse> {
  return postStrategyControl(strategyId, "resume");
}

export async function demoteStrategy(
  strategyId: string,
  reason?: string
): Promise<RiskActionResponse> {
  return postRiskAction(strategyId, "demote", reason);
}

export async function promoteStrategy(
  strategyId: string,
  reason?: string
): Promise<RiskActionResponse> {
  return postRiskAction(strategyId, "promote", reason);
}

export async function setStrategyQuota(
  strategyId: string,
  quotaPercent: number | { clear: true }
): Promise<RiskActionResponse> {
  const body =
    typeof quotaPercent === "number"
      ? { quota_percent: quotaPercent }
      : { clear: true };
  const raw = await fetchJson<RawRecord>(
    `/api/strategies/${encodeURIComponent(strategyId)}/quota`,
    {
      method: "POST",
      body: JSON.stringify(body),
    }
  );
  if (!raw || typeof raw !== "object") {
    throw new ApiError(200, "Empty quota response from the API");
  }
  return {
    ok: raw.ok !== false,
    strategy_id: asStr(raw.strategy_id, strategyId),
    action: asStr(raw.action, "quota"),
    new_tier: asStr(raw.new_tier, "UNKNOWN"),
    paused: raw.paused !== undefined ? Boolean(raw.paused) : undefined,
    message: asStr(raw.message),
    data_source: asStr(raw.data_source, "demo") as DataSource,
  };
}

export async function fetchOps(): Promise<OpsResponse> {
  return readOrFallback<OpsResponse>(async () => {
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
  }, getFallbackOps);
}

/**
 * Runs a live network probe through FastAPI. A simulated preview is returned
 * only when the console is already explicitly disconnected (last read fell back
 * to offline data) and the API is unreachable; every other failure is thrown.
 */
export async function runLatencyProbe(): Promise<{
  data: LatencyResponse;
  offline: boolean;
}> {
  try {
    const raw = await fetchJson<RawRecord>("/api/ops/latency", {
      method: "POST",
    });
    const data = adaptLatency(raw);
    if (!data) {
      throw new ApiError(200, "Latency probe returned an empty payload");
    }
    return { data, offline: false };
  } catch (err) {
    const disconnected =
      lastDataSource === "offline" &&
      err instanceof ApiError &&
      err.unreachable;
    if (!disconnected) throw err;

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

/**
 * BTC spot klines for the overview price chart. Served by FastAPI from
 * Binance REST (server-side, avoids browser geo-blocks); falls back to a
 * deterministic offline preview series when the API is unreachable. This
 * read intentionally does not drive the global online/offline status —
 * the overview payload owns that signal.
 */
export async function fetchBtcKlines(
  interval = "1m",
  limit = 240
): Promise<BtcKlinesResponse> {
  try {
    const qs = new URLSearchParams({ symbol: "BTCUSDT", interval, limit: String(limit) });
    const raw = await fetchJson<RawRecord>(`/api/market/klines?${qs.toString()}`);
    const points = (Array.isArray(raw.points) ? (raw.points as RawRecord[]) : [])
      .map((p) => ({
        t: asNum(p.t, 0),
        o: asNum(p.o, 0),
        h: asNum(p.h, 0),
        l: asNum(p.l, 0),
        c: asNum(p.c, 0),
        v: asNum(p.v, 0),
      }))
      .filter((p) => p.t > 0 && p.c > 0)
      .sort((a, b) => a.t - b.t);
    if (points.length === 0) return getFallbackBtcKlines(interval, limit);
    return {
      symbol: asStr(raw.symbol, "BTCUSDT"),
      interval: asStr(raw.interval, interval),
      data_source: asStr(raw.data_source, "binance"),
      points,
    };
  } catch {
    return getFallbackBtcKlines(interval, limit);
  }
}
