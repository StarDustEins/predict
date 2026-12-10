export type DataSource = "sqlite" | "demo" | "offline";
export type ModeFilter = "ALL" | "LIVE" | "PAPER";
export type RiskTier =
  | "PROFIT"
  | "WARMUP"
  | "SMALL_LOSS"
  | "DEMOTED_PAPER"
  | "PAPER"
  | string;

export interface HealthResponse {
  status: string;
  version: string;
  service_name: string;
  data_source: DataSource;
  db_path: string;
  db_exists: boolean;
  manifest_path: string;
  timestamp_utc: string;
}

export interface OverviewKpis {
  net_pnl: number;
  live_net_pnl: number;
  paper_net_pnl: number;
  roi_pct: number;
  win_rate_pct: number;
  profit_factor: number | null;
  total_windows: number;
  traded_windows: number;
  wins: number;
  losses: number;
  total_volume: number;
  total_fees: number;
  merged_shares: number;
  total_fills: number;
  maker_fills: number;
  taker_fills: number;
  maker_ratio_pct: number;
  live_strategy_count: number;
  paper_strategy_count: number;
  open_checkpoints: number;
  wallet_equity_usdc: number;
  allocated_pct: number;
  idle_cash_pct: number;
  /** Traded windows / settled windows. Null when nothing has settled. */
  participation_pct: number | null;
  /** 本轮（自服务启动）盈亏，与 TG 周期汇总卡同口径。 */
  session_started_at_utc: string;
  session_live_net_pnl: number;
  session_paper_net_pnl: number;
}

export interface EquityPoint {
  ts_utc: string;
  ts_bj: string;
  label: string;
  cumulative_pnl: number;
  window_pnl: number;
  live_pnl: number;
  paper_pnl: number;
  drawdown: number;
}

export interface StrategySummary {
  strategy_id: string;
  label: string;
  strategy_class: string;
  mode: "LIVE" | "PAPER" | string;
  symbol: string;
  timeframe: string;
  market?: string;
  feed_type?: string;
  uses_binance?: boolean;
  risk_tier: RiskTier;
  base_weight_pct: number;
  dynamic_weight_pct: number;
  pool_usdc: number;
  wins: number;
  losses: number;
  traded_windows: number;
  total_windows?: number;
  /** Settled windows for this slot's current mode, including flats. */
  settled_windows?: number;
  /** Shots inside settled_windows. Absent on offline sample cards. */
  participation_trades?: number;
  /**
   * 出手率. Null means no settled window yet.
   * Undefined on offline sample cards, which derive it from traded/total.
   */
  participation_pct?: number | null;
  in_position?: boolean;
  /** Operator pause. New live builds stay stopped until resume. */
  paused?: boolean;
  last_settled_at_bj?: string;
  win_rate_pct: number;
  net_pnl: number;
  roi_pct: number;
  rolling_pnl?: number;
  rolling_roi_pct?: number;
  drawdown?: number;
  max_drawdown?: number;
  consecutive_losses?: number;
  merged_shares?: number;
  total_volume?: number;
  /** 本轮（自服务启动） settled 窗口数 / 胜 / 负 / 净利润。与 TG 汇总卡同口径。 */
  session_trades?: number;
  session_wins?: number;
  session_losses?: number;
  session_net_pnl?: number;
  maker_ratio_pct?: number;
  bet_mode?: string;
  reason?: string;
  enabled?: boolean;
  status?: string;
}

export interface WindowRecord {
  window_id?: string | number;
  ts_utc?: string;
  ts_bj: string;
  strategy_id: string;
  strategy_label?: string;
  mode: string;
  symbol: string;
  timeframe?: string;
  condition_id: string;
  winner?: "UP" | "DN" | "DOWN" | string;
  up_shares?: number;
  dn_shares?: number;
  merged_shares?: number;
  cost_usdc: number;
  payout_usdc?: number;
  fees_usdc?: number;
  net_pnl: number;
  roi_pct?: number;
  fills_count?: number;
  status?: string;
}

export interface FillRecord {
  fill_id?: string | number;
  order_id: string;
  ts_utc?: string;
  ts_bj: string;
  strategy_id: string;
  strategy_label?: string;
  mode: string;
  symbol: string;
  condition_id: string;
  side: string;
  outcome: "UP" | "DN" | "DOWN" | string;
  /** BUILD / TP_LOCK / SOFT_SL / HARD_SL 等下单意图（后端 fills.intent）。 */
  intent?: string;
  liquidity: "MAKER" | "TAKER" | string;
  price: number;
  shares: number;
  notional_usdc: number;
  fee_usdc?: number;
  /** 成交时 Binance 现货中价（走势图标注纵轴优先取此值）。 */
  spot_mid?: number | null;
}

export interface KlinePoint {
  /** 开盘时间，epoch 毫秒（UTC）。 */
  t: number;
  o: number;
  h: number;
  l: number;
  c: number;
  v: number;
}

export interface BtcKlinesResponse {
  symbol: string;
  interval: string;
  data_source: string;
  points: KlinePoint[];
}

export interface CheckpointRecord {
  strategy_id: string;
  strategy_label?: string;
  mode: string;
  symbol: string;
  timeframe?: string;
  condition_id: string;
  up_shares: number;
  dn_shares: number;
  merged_shares: number;
  up_vwap?: number;
  dn_vwap?: number;
  cost_usdc?: number;
  pending_redeem_usdc: number;
  updated_at_bj?: string;
  expires_at_bj?: string;
  status?: string;
}

export interface OverviewResponse {
  data_source: DataSource;
  service_name: string;
  mode_filter: ModeFilter;
  generated_at_utc: string;
  kpis: OverviewKpis;
  equity_curve: EquityPoint[];
  strategies: StrategySummary[];
  recent_windows: WindowRecord[];
  open_checkpoints: CheckpointRecord[];
}

export interface StrategiesResponse {
  data_source: DataSource;
  service_name: string;
  total: number;
  live_count: number;
  paper_count: number;
  strategies: StrategySummary[];
  /** 服务启动时间（ISO UTC），session_* 统计的时间原点。 */
  session_started_at_utc?: string;
}

export interface StrategyDetailResponse {
  data_source: DataSource;
  strategy: StrategySummary;
  params: Record<string, unknown>;
  equity_curve: EquityPoint[];
  recent_windows: WindowRecord[];
  recent_fills: FillRecord[];
}

export interface TradesResponse {
  data_source: DataSource;
  tab: "windows" | "fills";
  total: number;
  limit: number;
  offset: number;
  windows: WindowRecord[];
  fills: FillRecord[];
}

export interface CheckpointsResponse {
  data_source: DataSource;
  count: number;
  checkpoints: CheckpointRecord[];
}

export interface RiskDecision {
  strategy_id: string;
  label?: string;
  /** Effective execution mode (a demoted LIVE slot is displayed as PAPER). */
  mode: string;
  /** Configured manifest slot mode (LIVE / PAPER), independent of demotion. */
  slot_mode: string;
  tier: RiskTier;
  previous_tier?: string | null;
  demoted: boolean;
  manual_override: "FORCE_PAPER" | "PROBATION" | string | null;
  perf_score: number | null;
  demoted_at_utc: string | null;
  evaluation_epoch_utc: string | null;
  trades?: number;
  wins: number;
  losses: number;
  net_pnl: number;
  roi_pct: number;
  rolling_pnl: number;
  rolling_roi_pct?: number;
  drawdown: number;
  consecutive_losses?: number;
  base_weight_pct: number;
  dynamic_weight_pct: number;
  pool_usdc: number;
  bet_mode: string;
  reason: string;
  can_demote: boolean;
  can_promote: boolean;
}

export interface RiskEvent {
  event_id?: string | number;
  ts_utc?: string;
  ts_bj: string;
  strategy_id: string;
  strategy_label?: string;
  prev_tier: RiskTier;
  new_tier: RiskTier;
  dynamic_weight_pct: number;
  reason: string;
  actor?: string;
}

export interface RiskConfig {
  /** Backend fraction (0.30 = 30%) of wallet equity never allocated to live pools. */
  cash_reserve_pct?: number;
  /** true = tier upgrades / pool expansions only at the 06:00 daily maintenance ratchet. */
  upgrades_only_at_daily_maintenance?: boolean;
  rebalance_interval_sec?: number;
  rebalance_interval_min?: number;
  rebalance_schedule?: string;
  max_allocation_pct?: number;
  min_idle_cash_pct?: number;
  demote_drawdown_pct?: number;
  profit_boost_multiplier?: number;
  [key: string]: unknown;
}

export interface RiskResponse {
  data_source: DataSource;
  evaluated_at_utc: string;
  wallet_equity_usdc: number | null;
  total_allocated_pct: number;
  idle_cash_pct: number;
  /** Idle (unallocated) cash in USDC; null when wallet equity is unknown. */
  idle_cash_usdc: number | null;
  /** Normalized cash reserve floor in percent (30 = 30%); null when not configured. */
  cash_reserve_pct: number | null;
  /** Upgrade ratchet policy; null when not reported by the backend. */
  upgrades_only_at_daily_maintenance: boolean | null;
  config: RiskConfig;
  decisions: RiskDecision[];
  events: RiskEvent[];
}

export interface RiskActionResponse {
  ok: boolean;
  strategy_id: string;
  action: string;
  new_tier: RiskTier;
  paused?: boolean;
  message: string;
  data_source: DataSource;
}

export interface ServerInfo {
  hostname: string;
  os: string;
  python_version?: string;
  uptime_sec?: number;
  uptime_human?: string;
  cpu_cores: number;
  cpu_load_1m: number;
  cpu_load_5m?: number;
  cpu_load_15m?: number;
  cpu_pct?: number;
  ram_used_bytes: number;
  ram_total_bytes: number;
  ram_pct: number;
  disk_used_bytes: number;
  disk_total_bytes: number;
  disk_pct: number;
  nofile_soft?: number;
  nofile_hard?: number;
  open_fds?: number;
  open_checkpoints?: number;
  sqlite?: {
    db_path: string;
    file_size_bytes: number;
    wal_size_bytes: number;
    journal_mode: string;
    integrity: string;
    page_count?: number;
  };
  systemd?: {
    service_name: string;
    active_state: string;
    sub_state?: string;
    pid?: number | null;
    memory_human?: string;
    started_at?: string;
    available?: boolean;
    n_restarts?: number;
    recent_error_count?: number;
    memory_mb?: number | null;
    memory_high_mb?: number | null;
    memory_max_mb?: number | null;
    limit_nofile_soft?: number | null;
    environment_file?: string | null;
  };
}

export interface LatencyEndpoint {
  name: string;
  url?: string;
  p50_ms: number | null;
  p95_ms: number | null;
  jitter_ms: number | null;
  ok_rate_pct: number;
  http_status: number | string | null;
  error?: string | null;
}

export interface LatencyResponse {
  timestamp_utc: string;
  proxy_url?: string | null;
  clock_skew_ms: number | null;
  clock_source?: string | null;
  endpoints: LatencyEndpoint[];
}

export interface MaintenanceConfig {
  schedule_bj?: string;
  unclaimed_redeem_sweep?: boolean;
  portfolio_rebalance?: boolean;
  cold_telemetry_archive?: boolean;
  sqlite_backup?: boolean;
  env_audit?: boolean;
  [key: string]: unknown;
}

export interface MaintenanceRun {
  run_id?: string | number;
  ts_bj: string;
  trigger: string;
  status: "OK" | "FAIL" | string;
  duration_sec: number;
  redeemed_usdc: number;
  redeemed_count?: number;
  tape_pruned?: number;
  wallet_before_usdc?: number | null;
  wallet_after_usdc?: number | null;
  backup_path?: string | null;
  env_grade?: string;
  env_score?: number;
  notes?: string;
}

export interface TearsheetReport {
  name: string;
  title?: string;
  strategy_id?: string;
  size_bytes?: number;
  modified_bj?: string;
  url?: string;
}

export interface OpsResponse {
  data_source: DataSource;
  server: ServerInfo;
  /** null until the first live network probe has been recorded. */
  latency: LatencyResponse | null;
  daily_maintenance_config: MaintenanceConfig;
  maintenance_runs: MaintenanceRun[];
  reports: TearsheetReport[];
}
