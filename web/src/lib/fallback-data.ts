import type {
  CheckpointRecord,
  CheckpointsResponse,
  BtcKlinesResponse,
  EquityPoint,
  FillRecord,
  KlinePoint,
  HealthResponse,
  LatencyResponse,
  ModeFilter,
  OpsResponse,
  OverviewResponse,
  RiskDecision,
  RiskEvent,
  RiskResponse,
  StrategiesResponse,
  StrategyDetailResponse,
  StrategySummary,
  TradesResponse,
  WindowRecord,
} from "./types";

const BASE_STRATEGIES: StrategySummary[] = [
  {
    strategy_id: "pure_15m_flb",
    label: "Pure-15m-FLB",
    strategy_class: "pure_poly",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "15m",
    market: "BTC 15m",
    feed_type: "Zero-Binance",
    uses_binance: false,
    risk_tier: "PROFIT",
    base_weight_pct: 22.0,
    dynamic_weight_pct: 25.5,
    pool_usdc: 2550.0,
    wins: 41,
    losses: 15,
    traded_windows: 56,
    total_windows: 64,
    win_rate_pct: 73.2,
    net_pnl: 418.65,
    roi_pct: 16.4,
    rolling_pnl: 142.3,
    rolling_roi_pct: 5.6,
    drawdown: -34.2,
    max_drawdown: -48.5,
    consecutive_losses: 0,
    merged_shares: 1842.5,
    total_volume: 6840.2,
    maker_ratio_pct: 91.4,
    bet_mode: "PERCENTAGE (1.08x)",
    reason: "Rolling 24h ROI +5.6%, positive expectancy above +1.5% threshold",
    enabled: true,
    status: "RUNNING",
  },
  {
    strategy_id: "pure_5m_l0",
    label: "Pure-5m-L0",
    strategy_class: "pure_poly",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "5m",
    market: "BTC 5m",
    feed_type: "Zero-Binance",
    uses_binance: false,
    risk_tier: "PROFIT",
    base_weight_pct: 18.0,
    dynamic_weight_pct: 20.5,
    pool_usdc: 2050.0,
    wins: 64,
    losses: 28,
    traded_windows: 92,
    total_windows: 112,
    win_rate_pct: 69.6,
    net_pnl: 312.4,
    roi_pct: 15.2,
    rolling_pnl: 96.8,
    rolling_roi_pct: 4.7,
    drawdown: -28.0,
    max_drawdown: -41.1,
    consecutive_losses: 1,
    merged_shares: 2310.0,
    total_volume: 7420.5,
    maker_ratio_pct: 94.2,
    bet_mode: "PERCENTAGE (1.08x)",
    reason: "Maker queue fill edge sustained across 92 windows",
    enabled: true,
    status: "RUNNING",
  },
  {
    strategy_id: "har_mr_1h",
    label: "HAR-MR-1h",
    strategy_class: "btc_1h_har_mr",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "1h",
    market: "BTC 1h",
    feed_type: "Binance BTC",
    uses_binance: true,
    risk_tier: "WARMUP",
    base_weight_pct: 14.0,
    dynamic_weight_pct: 12.0,
    pool_usdc: 1200.0,
    wins: 11,
    losses: 6,
    traded_windows: 17,
    total_windows: 20,
    win_rate_pct: 64.7,
    net_pnl: 74.15,
    roi_pct: 6.2,
    rolling_pnl: 38.4,
    rolling_roi_pct: 3.2,
    drawdown: -19.5,
    max_drawdown: -24.0,
    consecutive_losses: 0,
    merged_shares: 420.0,
    total_volume: 1980.0,
    maker_ratio_pct: 78.6,
    bet_mode: "PERCENTAGE (1.00x)",
    reason: "Sample size 17/25 windows — warmup cap active",
    enabled: true,
    status: "RUNNING",
  },
  {
    strategy_id: "twap_endgame_15m",
    label: "TWAP-Endgame 15m",
    strategy_class: "twap_endgame",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "15m",
    market: "BTC 15m",
    feed_type: "Binance BTC",
    uses_binance: true,
    risk_tier: "PROFIT",
    base_weight_pct: 16.0,
    dynamic_weight_pct: 18.0,
    pool_usdc: 1800.0,
    wins: 37,
    losses: 14,
    traded_windows: 51,
    total_windows: 58,
    win_rate_pct: 72.5,
    net_pnl: 264.8,
    roi_pct: 14.7,
    rolling_pnl: 84.5,
    rolling_roi_pct: 4.7,
    drawdown: -22.4,
    max_drawdown: -35.8,
    consecutive_losses: 0,
    merged_shares: 915.0,
    total_volume: 4920.0,
    maker_ratio_pct: 68.5,
    bet_mode: "PERCENTAGE (1.08x)",
    reason: "Late-window TWAP convergence edge confirmed",
    enabled: true,
    status: "RUNNING",
  },
  {
    strategy_id: "twap_endgame_1h",
    label: "TWAP-Endgame 1h",
    strategy_class: "twap_endgame",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "1h",
    market: "BTC 1h",
    feed_type: "Binance BTC",
    uses_binance: true,
    risk_tier: "SMALL_LOSS",
    base_weight_pct: 10.0,
    dynamic_weight_pct: 6.0,
    pool_usdc: 600.0,
    wins: 12,
    losses: 11,
    traded_windows: 23,
    total_windows: 26,
    win_rate_pct: 52.2,
    net_pnl: -38.9,
    roi_pct: -3.9,
    rolling_pnl: -26.2,
    rolling_roi_pct: -2.6,
    drawdown: -54.0,
    max_drawdown: -54.0,
    consecutive_losses: 2,
    merged_shares: 295.0,
    total_volume: 2210.4,
    maker_ratio_pct: 71.0,
    bet_mode: "MIN_FLOOR",
    reason: "Rolling drawdown -5.4% triggered dynamic haircut to 6.0%",
    enabled: true,
    status: "RUNNING",
  },
  {
    strategy_id: "twap_endgame_4h",
    label: "TWAP-Endgame 4h",
    strategy_class: "twap_endgame",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "4h",
    market: "BTC 4h",
    feed_type: "Binance BTC",
    uses_binance: true,
    risk_tier: "DEMOTED_PAPER",
    base_weight_pct: 6.0,
    dynamic_weight_pct: 0.0,
    pool_usdc: 0.0,
    wins: 4,
    losses: 8,
    traded_windows: 12,
    total_windows: 14,
    win_rate_pct: 33.3,
    net_pnl: -91.4,
    roi_pct: -15.2,
    rolling_pnl: -72.0,
    rolling_roi_pct: -12.0,
    drawdown: -98.5,
    max_drawdown: -98.5,
    consecutive_losses: 4,
    merged_shares: 110.0,
    total_volume: 1180.0,
    maker_ratio_pct: 64.0,
    bet_mode: "PAPER_ONLY",
    reason: "4 consecutive losses & -12.0% rolling ROI; auto-demoted to paper",
    enabled: true,
    status: "DEMOTED",
  },
  {
    strategy_id: "preopen_5m_mr",
    label: "PreOpen-5m-MR",
    strategy_class: "btc_5m_preopen_mr",
    mode: "PAPER",
    symbol: "BTC",
    timeframe: "5m",
    market: "BTC 5m",
    feed_type: "Binance BTC",
    uses_binance: true,
    risk_tier: "WARMUP",
    base_weight_pct: 0.0,
    dynamic_weight_pct: 0.0,
    pool_usdc: 500.0,
    wins: 29,
    losses: 15,
    traded_windows: 44,
    total_windows: 52,
    win_rate_pct: 65.9,
    net_pnl: 118.4,
    roi_pct: 11.8,
    rolling_pnl: 44.2,
    rolling_roi_pct: 4.4,
    drawdown: -18.5,
    max_drawdown: -29.0,
    consecutive_losses: 0,
    merged_shares: 610.0,
    total_volume: 2940.0,
    maker_ratio_pct: 82.0,
    bet_mode: "PAPER_ONLY",
    reason: "Paper shadow validation — awaiting 100-window calibration gate",
    enabled: true,
    status: "PAPER",
  },
  {
    strategy_id: "eth_5m_paper",
    label: "ETH-5m-Paper",
    strategy_class: "pure_poly",
    mode: "PAPER",
    symbol: "ETH",
    timeframe: "5m",
    market: "ETH 5m",
    feed_type: "Zero-Binance",
    uses_binance: false,
    risk_tier: "WARMUP",
    base_weight_pct: 0.0,
    dynamic_weight_pct: 0.0,
    pool_usdc: 500.0,
    wins: 24,
    losses: 14,
    traded_windows: 38,
    total_windows: 46,
    win_rate_pct: 63.2,
    net_pnl: 64.9,
    roi_pct: 6.5,
    rolling_pnl: 21.6,
    rolling_roi_pct: 2.2,
    drawdown: -24.1,
    max_drawdown: -31.0,
    consecutive_losses: 1,
    merged_shares: 485.0,
    total_volume: 2120.0,
    maker_ratio_pct: 89.5,
    bet_mode: "PAPER_ONLY",
    reason: "ETH orderbook depth paper benchmark",
    enabled: true,
    status: "PAPER",
  },
  {
    strategy_id: "sol_5m_paper",
    label: "SOL-5m-Paper",
    strategy_class: "pure_poly",
    mode: "PAPER",
    symbol: "SOL",
    timeframe: "5m",
    market: "SOL 5m",
    feed_type: "Zero-Binance",
    uses_binance: false,
    risk_tier: "SMALL_LOSS",
    base_weight_pct: 0.0,
    dynamic_weight_pct: 0.0,
    pool_usdc: 500.0,
    wins: 16,
    losses: 17,
    traded_windows: 33,
    total_windows: 40,
    win_rate_pct: 48.5,
    net_pnl: -22.3,
    roi_pct: -2.2,
    rolling_pnl: -14.8,
    rolling_roi_pct: -1.5,
    drawdown: -38.4,
    max_drawdown: -38.4,
    consecutive_losses: 2,
    merged_shares: 312.0,
    total_volume: 1640.0,
    maker_ratio_pct: 86.1,
    bet_mode: "PAPER_ONLY",
    reason: "SOL spread widening during low-liquidity Asian session",
    enabled: true,
    status: "PAPER",
  },
];

// Mutable offline copy so demote/promote clicks visibly work in OFFLINE PREVIEW
const offlineStrategies: StrategySummary[] = BASE_STRATEGIES.map((s) => ({
  ...s,
}));

const offlineRiskEvents: RiskEvent[] = [
  {
    event_id: 104,
    ts_utc: "2026-12-07T10:15:00Z",
    ts_bj: "12-07 18:15",
    strategy_id: "twap_endgame_4h",
    strategy_label: "TWAP-Endgame 4h",
    prev_tier: "SMALL_LOSS",
    new_tier: "DEMOTED_PAPER",
    dynamic_weight_pct: 0.0,
    reason: "4 consecutive losses & -12.0% rolling ROI breach",
    actor: "risk-engine",
  },
  {
    event_id: 103,
    ts_utc: "2026-12-07T08:00:00Z",
    ts_bj: "12-07 16:00",
    strategy_id: "pure_15m_flb",
    strategy_label: "Pure-15m-FLB",
    prev_tier: "WARMUP",
    new_tier: "PROFIT",
    dynamic_weight_pct: 25.5,
    reason: "Scaled up +3.5% weight after 50+ windows at 73.2% WR",
    actor: "risk-engine",
  },
  {
    event_id: 102,
    ts_utc: "2026-12-07T04:00:00Z",
    ts_bj: "12-07 12:00",
    strategy_id: "twap_endgame_1h",
    strategy_label: "TWAP-Endgame 1h",
    prev_tier: "PROFIT",
    new_tier: "SMALL_LOSS",
    dynamic_weight_pct: 6.0,
    reason: "Rolling PnL dipped to -$26.20; reduced to MIN_FLOOR",
    actor: "risk-engine",
  },
  {
    event_id: 101,
    ts_utc: "2026-12-06T22:00:00Z",
    ts_bj: "12-07 06:00",
    strategy_id: "pure_5m_l0",
    strategy_label: "Pure-5m-L0",
    prev_tier: "PROFIT",
    new_tier: "PROFIT",
    dynamic_weight_pct: 20.5,
    reason: "Daily 06:00 rebalance reaffirmed 1.08x Kelly cap",
    actor: "daily-maint",
  },
];

const FALLBACK_EQUITY_CURVE: EquityPoint[] = [
  { ts_utc: "2026-12-06T12:00:00Z", ts_bj: "12-06 20:00", label: "20:00", cumulative_pnl: 0.0, window_pnl: 0.0, live_pnl: 0.0, paper_pnl: 0.0, drawdown: 0.0 },
  { ts_utc: "2026-12-06T14:00:00Z", ts_bj: "12-06 22:00", label: "22:00", cumulative_pnl: 84.2, window_pnl: 84.2, live_pnl: 68.4, paper_pnl: 15.8, drawdown: 0.0 },
  { ts_utc: "2026-12-06T16:00:00Z", ts_bj: "12-07 00:00", label: "00:00", cumulative_pnl: 162.8, window_pnl: 78.6, live_pnl: 132.1, paper_pnl: 30.7, drawdown: 0.0 },
  { ts_utc: "2026-12-06T18:00:00Z", ts_bj: "12-07 02:00", label: "02:00", cumulative_pnl: 138.4, window_pnl: -24.4, live_pnl: 110.2, paper_pnl: 28.2, drawdown: -24.4 },
  { ts_utc: "2026-12-06T20:00:00Z", ts_bj: "12-07 04:00", label: "04:00", cumulative_pnl: 274.5, window_pnl: 136.1, live_pnl: 229.0, paper_pnl: 45.5, drawdown: 0.0 },
  { ts_utc: "2026-12-06T22:00:00Z", ts_bj: "12-07 06:00", label: "06:00", cumulative_pnl: 396.0, window_pnl: 121.5, live_pnl: 334.2, paper_pnl: 61.8, drawdown: 0.0 },
  { ts_utc: "2026-12-07T00:00:00Z", ts_bj: "12-07 08:00", label: "08:00", cumulative_pnl: 482.3, window_pnl: 86.3, live_pnl: 405.6, paper_pnl: 76.7, drawdown: 0.0 },
  { ts_utc: "2026-12-07T02:00:00Z", ts_bj: "12-07 10:00", label: "10:00", cumulative_pnl: 441.7, window_pnl: -40.6, live_pnl: 368.1, paper_pnl: 73.6, drawdown: -40.6 },
  { ts_utc: "2026-12-07T04:00:00Z", ts_bj: "12-07 12:00", label: "12:00", cumulative_pnl: 618.9, window_pnl: 177.2, live_pnl: 519.4, paper_pnl: 99.5, drawdown: 0.0 },
  { ts_utc: "2026-12-07T06:00:00Z", ts_bj: "12-07 14:00", label: "14:00", cumulative_pnl: 764.2, window_pnl: 145.3, live_pnl: 642.8, paper_pnl: 121.4, drawdown: 0.0 },
  { ts_utc: "2026-12-07T08:00:00Z", ts_bj: "12-07 16:00", label: "16:00", cumulative_pnl: 912.6, window_pnl: 148.4, live_pnl: 771.2, paper_pnl: 141.4, drawdown: 0.0 },
  { ts_utc: "2026-12-07T10:00:00Z", ts_bj: "12-07 18:00", label: "18:00", cumulative_pnl: 1024.1, window_pnl: 111.5, live_pnl: 869.5, paper_pnl: 154.6, drawdown: 0.0 },
  { ts_utc: "2026-12-07T11:45:00Z", ts_bj: "12-07 19:45", label: "19:45", cumulative_pnl: 1100.7, window_pnl: 76.6, live_pnl: 939.7, paper_pnl: 161.0, drawdown: 0.0 },
];

const FALLBACK_WINDOWS: WindowRecord[] = [
  {
    window_id: "w_9012",
    ts_utc: "2026-12-07T11:45:00Z",
    ts_bj: "12-07 19:45",
    strategy_id: "pure_15m_flb",
    strategy_label: "Pure-15m-FLB",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "15m",
    condition_id: "0x9f3c7a81e24b0a51d7e92c3481af20b7e11c4d8a",
    winner: "UP",
    up_shares: 142.0,
    dn_shares: 38.0,
    merged_shares: 38.0,
    cost_usdc: 112.4,
    payout_usdc: 142.0,
    fees_usdc: 0.0,
    net_pnl: 29.6,
    roi_pct: 26.3,
    fills_count: 6,
  },
  {
    window_id: "w_9011",
    ts_utc: "2026-12-07T11:40:00Z",
    ts_bj: "12-07 19:40",
    strategy_id: "pure_5m_l0",
    strategy_label: "Pure-5m-L0",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "5m",
    condition_id: "0x41a82e90b3f74c158a290df11b6e24c910a5e8f1",
    winner: "DN",
    up_shares: 25.0,
    dn_shares: 108.0,
    merged_shares: 25.0,
    cost_usdc: 89.5,
    payout_usdc: 108.0,
    fees_usdc: 0.0,
    net_pnl: 18.5,
    roi_pct: 20.7,
    fills_count: 5,
  },
  {
    window_id: "w_9010",
    ts_utc: "2026-12-07T11:30:00Z",
    ts_bj: "12-07 19:30",
    strategy_id: "twap_endgame_15m",
    strategy_label: "TWAP-Endgame 15m",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "15m",
    condition_id: "0x7c204d9e81a35f6012c94b7d53e08a196c4f21b0",
    winner: "UP",
    up_shares: 165.0,
    dn_shares: 0.0,
    merged_shares: 0.0,
    cost_usdc: 136.95,
    payout_usdc: 165.0,
    fees_usdc: 0.42,
    net_pnl: 27.63,
    roi_pct: 20.2,
    fills_count: 4,
  },
  {
    window_id: "w_9009",
    ts_utc: "2026-12-07T11:25:00Z",
    ts_bj: "12-07 19:25",
    strategy_id: "preopen_5m_mr",
    strategy_label: "PreOpen-5m-MR",
    mode: "PAPER",
    symbol: "BTC",
    timeframe: "5m",
    condition_id: "0x2e641b09c8a74d31f5b8e1204c9a37d61e80b2a4",
    winner: "UP",
    up_shares: 72.0,
    dn_shares: 18.0,
    merged_shares: 18.0,
    cost_usdc: 58.2,
    payout_usdc: 72.0,
    fees_usdc: 0.0,
    net_pnl: 13.8,
    roi_pct: 23.7,
    fills_count: 3,
  },
  {
    window_id: "w_9008",
    ts_utc: "2026-12-07T11:00:00Z",
    ts_bj: "12-07 19:00",
    strategy_id: "twap_endgame_1h",
    strategy_label: "TWAP-Endgame 1h",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "1h",
    condition_id: "0x5d8a19c2e4b07f36a192c84d60e5b3f8210a94c7",
    winner: "DN",
    up_shares: 60.0,
    dn_shares: 45.0,
    merged_shares: 45.0,
    cost_usdc: 57.9,
    payout_usdc: 45.0,
    fees_usdc: 0.18,
    net_pnl: -13.08,
    roi_pct: -22.6,
    fills_count: 4,
  },
  {
    window_id: "w_9007",
    ts_utc: "2026-12-07T11:00:00Z",
    ts_bj: "12-07 19:00",
    strategy_id: "har_mr_1h",
    strategy_label: "HAR-MR-1h",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "1h",
    condition_id: "0x8b173f4e2a906c58d1b4e7309f2c85a64d1e07b9",
    winner: "UP",
    up_shares: 95.0,
    dn_shares: 20.0,
    merged_shares: 20.0,
    cost_usdc: 79.4,
    payout_usdc: 95.0,
    fees_usdc: 0.0,
    net_pnl: 15.6,
    roi_pct: 19.6,
    fills_count: 5,
  },
  {
    window_id: "w_9006",
    ts_utc: "2026-12-07T10:55:00Z",
    ts_bj: "12-07 18:55",
    strategy_id: "eth_5m_paper",
    strategy_label: "ETH-5m-Paper",
    mode: "PAPER",
    symbol: "ETH",
    timeframe: "5m",
    condition_id: "0x3a91c5d7e80b24f61a3c9e5082d7b4a16f0c82e3",
    winner: "DN",
    up_shares: 20.0,
    dn_shares: 84.0,
    merged_shares: 20.0,
    cost_usdc: 72.6,
    payout_usdc: 84.0,
    fees_usdc: 0.0,
    net_pnl: 11.4,
    roi_pct: 15.7,
    fills_count: 4,
  },
  {
    window_id: "w_9005",
    ts_utc: "2026-12-07T10:50:00Z",
    ts_bj: "12-07 18:50",
    strategy_id: "sol_5m_paper",
    strategy_label: "SOL-5m-Paper",
    mode: "PAPER",
    symbol: "SOL",
    timeframe: "5m",
    condition_id: "0x6e04a2b8c9d15f730b4a8e219c6d3f507a1b84e2",
    winner: "UP",
    up_shares: 30.0,
    dn_shares: 55.0,
    merged_shares: 30.0,
    cost_usdc: 46.8,
    payout_usdc: 30.0,
    fees_usdc: 0.0,
    net_pnl: -16.8,
    roi_pct: -35.9,
    fills_count: 3,
  },
];

const FALLBACK_FILLS: FillRecord[] = [
  {
    fill_id: "f_44821",
    order_id: "ord_01JEV8A9M2QX7K",
    ts_utc: "2026-12-07T11:44:12Z",
    ts_bj: "12-07 19:44:12",
    strategy_id: "pure_15m_flb",
    strategy_label: "Pure-15m-FLB",
    mode: "LIVE",
    symbol: "BTC",
    condition_id: "0x9f3c7a81e24b0a51d7e92c3481af20b7e11c4d8a",
    side: "BUY",
    outcome: "UP",
    liquidity: "MAKER",
    price: 0.542,
    shares: 68.0,
    notional_usdc: 36.86,
    fee_usdc: 0.0,
  },
  {
    fill_id: "f_44820",
    order_id: "ord_01JEV89T1WP4ZB",
    ts_utc: "2026-12-07T11:43:48Z",
    ts_bj: "12-07 19:43:48",
    strategy_id: "pure_15m_flb",
    strategy_label: "Pure-15m-FLB",
    mode: "LIVE",
    symbol: "BTC",
    condition_id: "0x9f3c7a81e24b0a51d7e92c3481af20b7e11c4d8a",
    side: "BUY",
    outcome: "DN",
    liquidity: "MAKER",
    price: 0.435,
    shares: 38.0,
    notional_usdc: 16.53,
    fee_usdc: 0.0,
  },
  {
    fill_id: "f_44819",
    order_id: "ord_01JEV87R8NM5YC",
    ts_utc: "2026-12-07T11:39:14Z",
    ts_bj: "12-07 19:39:14",
    strategy_id: "pure_5m_l0",
    strategy_label: "Pure-5m-L0",
    mode: "LIVE",
    symbol: "BTC",
    condition_id: "0x41a82e90b3f74c158a290df11b6e24c910a5e8f1",
    side: "BUY",
    outcome: "DN",
    liquidity: "MAKER",
    price: 0.595,
    shares: 58.0,
    notional_usdc: 34.51,
    fee_usdc: 0.0,
  },
  {
    fill_id: "f_44818",
    order_id: "ord_01JEV84L3KV9XD",
    ts_utc: "2026-12-07T11:29:22Z",
    ts_bj: "12-07 19:29:22",
    strategy_id: "twap_endgame_15m",
    strategy_label: "TWAP-Endgame 15m",
    mode: "LIVE",
    symbol: "BTC",
    condition_id: "0x7c204d9e81a35f6012c94b7d53e08a196c4f21b0",
    side: "BUY",
    outcome: "UP",
    liquidity: "TAKER",
    price: 0.83,
    shares: 85.0,
    notional_usdc: 70.55,
    fee_usdc: 0.21,
  },
  {
    fill_id: "f_44817",
    order_id: "ord_01JEV82E7JH2WA",
    ts_utc: "2026-12-07T11:24:05Z",
    ts_bj: "12-07 19:24:05",
    strategy_id: "preopen_5m_mr",
    strategy_label: "PreOpen-5m-MR",
    mode: "PAPER",
    symbol: "BTC",
    timeframe: "5m",
    condition_id: "0x2e641b09c8a74d31f5b8e1204c9a37d61e80b2a4",
    side: "BUY",
    outcome: "UP",
    liquidity: "MAKER",
    price: 0.562,
    shares: 72.0,
    notional_usdc: 40.46,
    fee_usdc: 0.0,
  } as FillRecord,
  {
    fill_id: "f_44816",
    order_id: "ord_01JEV79P4FG8VE",
    ts_utc: "2026-12-07T10:58:40Z",
    ts_bj: "12-07 18:58:40",
    strategy_id: "har_mr_1h",
    strategy_label: "HAR-MR-1h",
    mode: "LIVE",
    symbol: "BTC",
    condition_id: "0x8b173f4e2a906c58d1b4e7309f2c85a64d1e07b9",
    side: "BUY",
    outcome: "UP",
    liquidity: "MAKER",
    price: 0.618,
    shares: 95.0,
    notional_usdc: 58.71,
    fee_usdc: 0.0,
  },
];

const FALLBACK_CHECKPOINTS: CheckpointRecord[] = [
  {
    strategy_id: "pure_15m_flb",
    strategy_label: "Pure-15m-FLB",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "15m",
    condition_id: "0xb14e8d20a7c39f51e4028b6d9a31c7f452e018a9",
    up_shares: 112.0,
    dn_shares: 46.0,
    merged_shares: 46.0,
    up_vwap: 0.528,
    dn_vwap: 0.449,
    cost_usdc: 79.79,
    pending_redeem_usdc: 46.0,
    updated_at_bj: "12-07 19:57",
    status: "ACTIVE",
  },
  {
    strategy_id: "pure_5m_l0",
    strategy_label: "Pure-5m-L0",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "5m",
    condition_id: "0xc82a5f19e3b04d67a19e5c284f7b03d196a42e5c",
    up_shares: 34.0,
    dn_shares: 88.0,
    merged_shares: 34.0,
    up_vwap: 0.431,
    dn_vwap: 0.544,
    cost_usdc: 62.52,
    pending_redeem_usdc: 34.0,
    updated_at_bj: "12-07 19:58",
    status: "ACTIVE",
  },
  {
    strategy_id: "har_mr_1h",
    strategy_label: "HAR-MR-1h",
    mode: "LIVE",
    symbol: "BTC",
    timeframe: "1h",
    condition_id: "0xd49c1a73b8e20f64c517a9d03e84b2f610c95a3d",
    up_shares: 74.0,
    dn_shares: 15.0,
    merged_shares: 15.0,
    up_vwap: 0.592,
    dn_vwap: 0.388,
    cost_usdc: 49.63,
    pending_redeem_usdc: 15.0,
    updated_at_bj: "12-07 19:55",
    status: "ACTIVE",
  },
];

export function getFallbackHealth(): HealthResponse {
  return {
    status: "offline",
    version: "1.0.0",
    service_name: "poly-mm-nautilus",
    data_source: "offline",
    db_path: "data/poly_mm_ledger.sqlite3",
    db_exists: false,
    manifest_path: "config/manifest.yaml",
    timestamp_utc: new Date().toISOString(),
  };
}

export function getFallbackOverview(
  mode: ModeFilter = "ALL",
  strategyIds?: string[]
): OverviewResponse {
  const strategies = offlineStrategies.map((s) => ({ ...s }));
  const idSet = strategyIds && strategyIds.length > 0 ? new Set(strategyIds) : null;
  const kpiStrategies = idSet
    ? strategies.filter((s) => idSet.has(s.strategy_id))
    : mode === "ALL"
      ? strategies
      : strategies.filter((s) => s.mode.toUpperCase() === mode);
  const liveStrategies = kpiStrategies.filter((s) => s.mode === "LIVE");
  const paperStrategies = kpiStrategies.filter((s) => s.mode === "PAPER");

  const liveNetPnl = liveStrategies.reduce((acc, s) => acc + s.net_pnl, 0);
  const paperNetPnl = paperStrategies.reduce((acc, s) => acc + s.net_pnl, 0);
  const netPnl = idSet
    ? liveNetPnl + paperNetPnl
    : mode === "LIVE"
      ? liveNetPnl
      : mode === "PAPER"
        ? paperNetPnl
        : liveNetPnl + paperNetPnl;

  const wins = kpiStrategies.reduce((acc, s) => acc + s.wins, 0);
  const losses = kpiStrategies.reduce((acc, s) => acc + s.losses, 0);
  const tradedWindows = wins + losses;
  const settledWindows = kpiStrategies.reduce(
    (acc, s) => acc + (s.total_windows ?? s.traded_windows),
    0
  );
  const allocatedPct = strategies
    .filter((s) => s.mode === "LIVE")
    .reduce((acc, s) => acc + s.dynamic_weight_pct, 0);

  const equityCurve = FALLBACK_EQUITY_CURVE.map((pt) => ({
    ...pt,
    cumulative_pnl:
      mode === "LIVE"
        ? pt.live_pnl
        : mode === "PAPER"
          ? pt.paper_pnl
          : pt.cumulative_pnl,
  }));

  const recentWindows = idSet
    ? FALLBACK_WINDOWS.filter((w) => idSet.has(w.strategy_id))
    : mode === "ALL"
      ? FALLBACK_WINDOWS
      : FALLBACK_WINDOWS.filter((w) => w.mode.toUpperCase() === mode);

  const openCheckpoints = idSet
    ? FALLBACK_CHECKPOINTS.filter((c) => idSet.has(c.strategy_id))
    : mode === "ALL"
      ? FALLBACK_CHECKPOINTS
      : FALLBACK_CHECKPOINTS.filter((c) => c.mode.toUpperCase() === mode);

  return {
    data_source: "offline",
    service_name: "poly-mm-nautilus",
    mode_filter: mode,
    generated_at_utc: new Date().toISOString(),
    kpis: {
      net_pnl: Number(netPnl.toFixed(2)),
      live_net_pnl: Number(liveNetPnl.toFixed(2)),
      paper_net_pnl: Number(paperNetPnl.toFixed(2)),
      roi_pct: mode === "PAPER" ? 10.7 : mode === "LIVE" ? 11.4 : 11.0,
      win_rate_pct: tradedWindows > 0 ? Number(((wins / tradedWindows) * 100).toFixed(1)) : 0,
      profit_factor: mode === "PAPER" ? 2.14 : 2.48,
      total_windows: settledWindows,
      traded_windows: tradedWindows,
      wins,
      losses,
      total_volume: kpiStrategies.reduce(
        (acc, s) => acc + (s.total_volume ?? 0),
        0
      ),
      total_fees: 3.84,
      merged_shares: kpiStrategies.reduce(
        (acc, s) => acc + (s.merged_shares ?? 0),
        0
      ),
      total_fills: 1284,
      maker_fills: 1098,
      taker_fills: 186,
      maker_ratio_pct: 85.5,
      live_strategy_count: liveStrategies.length,
      paper_strategy_count: paperStrategies.length,
      open_checkpoints: openCheckpoints.length,
      wallet_equity_usdc: 10000.0,
      allocated_pct: Number(allocatedPct.toFixed(1)),
      idle_cash_pct: Number(Math.max(0, 100 - allocatedPct).toFixed(1)),
      participation_pct:
        settledWindows > 0
          ? Number(((tradedWindows / settledWindows) * 100).toFixed(2))
          : null,
      session_started_at_utc: "",
      session_live_net_pnl: 0,
      session_paper_net_pnl: 0,
    },
    equity_curve: equityCurve,
    strategies,
    recent_windows: recentWindows,
    open_checkpoints: openCheckpoints,
  };
}

export function getFallbackStrategies(): StrategiesResponse {
  const strategies = offlineStrategies.map((s) => ({ ...s }));
  return {
    data_source: "offline",
    service_name: "poly-mm-nautilus",
    total: strategies.length,
    live_count: strategies.filter((s) => s.mode === "LIVE").length,
    paper_count: strategies.filter((s) => s.mode === "PAPER").length,
    strategies,
  };
}

export function getFallbackStrategyDetail(
  strategyId: string
): StrategyDetailResponse {
  const found =
    offlineStrategies.find((s) => s.strategy_id === strategyId) ??
    offlineStrategies[0];
  const scale = found.net_pnl / 1100.7;

  const equityCurve: EquityPoint[] = FALLBACK_EQUITY_CURVE.map((pt) => ({
    ...pt,
    cumulative_pnl: Number((pt.cumulative_pnl * scale).toFixed(2)),
    window_pnl: Number((pt.window_pnl * scale).toFixed(2)),
    drawdown: Number((pt.drawdown * Math.abs(scale)).toFixed(2)),
  }));

  return {
    data_source: "offline",
    strategy: { ...found },
    params: {
      strategy_class: found.strategy_class,
      symbol: found.symbol,
      timeframe: found.timeframe,
      feed_source: found.uses_binance ? "binance_btc_ws + clob" : "polymarket_clob_only",
      execution_invariant: "BUY_ONLY_ZERO_SELL",
      min_edge_bps: found.strategy_class === "pure_poly" ? 145 : 190,
      max_spread_cents: found.timeframe === "5m" ? 4.5 : 3.0,
      merge_recycle_threshold_shares: 10.0,
      kelly_fraction: found.risk_tier === "PROFIT" ? 0.28 : 0.18,
      base_weight_pct: found.base_weight_pct,
      max_open_orders_per_side: 2,
      order_ttl_sec: found.timeframe === "5m" ? 18 : 45,
    },
    equity_curve: equityCurve,
    recent_windows: FALLBACK_WINDOWS.filter(
      (w) => w.strategy_id === found.strategy_id
    ),
    recent_fills: FALLBACK_FILLS.filter(
      (f) => f.strategy_id === found.strategy_id
    ),
  };
}

export function getFallbackTrades(params: {
  tab: "windows" | "fills";
  mode?: ModeFilter;
  strategy_id?: string;
  symbol?: string;
  q?: string;
  limit?: number;
  offset?: number;
}): TradesResponse {
  const limit = params.limit ?? 50;
  const offset = params.offset ?? 0;
  const q = (params.q ?? "").trim().toLowerCase();

  const filterItem = (item: {
    mode: string;
    strategy_id: string;
    symbol: string;
    condition_id: string;
    order_id?: string;
  }) => {
    if (params.mode && params.mode !== "ALL" && item.mode.toUpperCase() !== params.mode) {
      return false;
    }
    if (params.strategy_id && params.strategy_id !== "ALL" && item.strategy_id !== params.strategy_id) {
      return false;
    }
    if (params.symbol && params.symbol !== "ALL" && item.symbol.toUpperCase() !== params.symbol.toUpperCase()) {
      return false;
    }
    if (q) {
      const hay = `${item.condition_id} ${item.order_id ?? ""} ${item.strategy_id}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  };

  if (params.tab === "fills") {
    const filtered = FALLBACK_FILLS.filter(filterItem);
    return {
      data_source: "offline",
      tab: "fills",
      total: filtered.length,
      limit,
      offset,
      windows: [],
      fills: filtered.slice(offset, offset + limit),
    };
  }

  const filtered = FALLBACK_WINDOWS.filter(filterItem);
  return {
    data_source: "offline",
    tab: "windows",
    total: filtered.length,
    limit,
    offset,
    windows: filtered.slice(offset, offset + limit),
    fills: [],
  };
}

export function getFallbackCheckpoints(): CheckpointsResponse {
  return {
    data_source: "offline",
    count: FALLBACK_CHECKPOINTS.length,
    checkpoints: FALLBACK_CHECKPOINTS,
  };
}

export function getFallbackRisk(): RiskResponse {
  const live = offlineStrategies.filter((s) => s.mode === "LIVE");
  const allocated = live.reduce((acc, s) => acc + s.dynamic_weight_pct, 0);

  const decisions: RiskDecision[] = offlineStrategies.map((s) => {
    const slotMode = s.mode.toUpperCase();
    const demoted = s.risk_tier === "DEMOTED_PAPER";
    return {
      strategy_id: s.strategy_id,
      label: s.label,
      mode: demoted ? "PAPER" : slotMode,
      slot_mode: slotMode,
      tier: s.risk_tier,
      previous_tier: null,
      demoted,
      manual_override: null,
      perf_score: null,
      demoted_at_utc: null,
      evaluation_epoch_utc: null,
      wins: s.wins,
      losses: s.losses,
      net_pnl: s.net_pnl,
      roi_pct: s.roi_pct,
      rolling_pnl: s.rolling_pnl ?? 0,
      rolling_roi_pct: s.rolling_roi_pct ?? 0,
      drawdown: s.drawdown ?? 0,
      consecutive_losses: s.consecutive_losses ?? 0,
      base_weight_pct: s.base_weight_pct,
      dynamic_weight_pct: s.dynamic_weight_pct,
      pool_usdc: s.pool_usdc,
      bet_mode:
        s.bet_mode ?? (slotMode === "PAPER" ? "PAPER_ONLY" : "PERCENTAGE (1.00x)"),
      reason: s.reason ?? "Active portfolio allocation",
      can_demote: slotMode === "LIVE" && !demoted,
      can_promote: demoted,
    };
  });

  const walletEquity = 10000.0;
  const idleCashPct = Number(Math.max(0, 100 - allocated).toFixed(1));

  return {
    data_source: "offline",
    evaluated_at_utc: new Date().toISOString(),
    wallet_equity_usdc: walletEquity,
    total_allocated_pct: Number(allocated.toFixed(1)),
    idle_cash_pct: idleCashPct,
    idle_cash_usdc: Number(((walletEquity * idleCashPct) / 100).toFixed(2)),
    cash_reserve_pct: 30,
    upgrades_only_at_daily_maintenance: true,
    config: {
      cash_reserve_pct: 0.3,
      upgrades_only_at_daily_maintenance: true,
      rebalance_interval_min: 15,
      rebalance_schedule: "Every 15m + 06:00 BJ",
      max_allocation_pct: 90.0,
      min_idle_cash_pct: 10.0,
      demote_drawdown_pct: 10.0,
      profit_boost_multiplier: 1.08,
    },
    decisions,
    events: [...offlineRiskEvents],
  };
}

export function getFallbackLatency(): LatencyResponse {
  return {
    timestamp_utc: new Date().toISOString(),
    proxy_url: "direct://eu-west-1",
    clock_skew_ms: 1.8,
    clock_source: "chrony/ntp-pool",
    endpoints: [
      {
        name: "Polymarket CLOB",
        url: "https://clob.polymarket.com/time",
        p50_ms: 18.4,
        p95_ms: 29.1,
        jitter_ms: 3.2,
        ok_rate_pct: 100.0,
        http_status: 200,
      },
      {
        name: "Polymarket Gamma",
        url: "https://gamma-api.polymarket.com/markets",
        p50_ms: 42.6,
        p95_ms: 68.3,
        jitter_ms: 7.4,
        ok_rate_pct: 100.0,
        http_status: 200,
      },
      {
        name: "Polymarket Relayer",
        url: "https://relayer-v2.polymarket.com/health",
        p50_ms: 31.2,
        p95_ms: 49.8,
        jitter_ms: 5.1,
        ok_rate_pct: 100.0,
        http_status: 200,
      },
      {
        name: "Binance Spot API",
        url: "https://api.binance.com/api/v3/time",
        p50_ms: 24.7,
        p95_ms: 38.5,
        jitter_ms: 4.0,
        ok_rate_pct: 100.0,
        http_status: 200,
      },
      {
        name: "Telegram Bot API",
        url: "https://api.telegram.org",
        p50_ms: 56.8,
        p95_ms: 89.2,
        jitter_ms: 11.3,
        ok_rate_pct: 100.0,
        http_status: 200,
      },
    ],
  };
}

export function getFallbackOps(): OpsResponse {
  return {
    data_source: "offline",
    server: {
      hostname: "poly-mm-prod-01",
      os: "Ubuntu 24.04.2 LTS (x86_64)",
      python_version: "3.12.8",
      uptime_sec: 1248300,
      uptime_human: "14d 10h 45m",
      cpu_cores: 8,
      cpu_load_1m: 1.18,
      cpu_load_5m: 1.04,
      cpu_load_15m: 0.96,
      cpu_pct: 14.8,
      ram_used_bytes: 5_261_334_937,
      ram_total_bytes: 17_179_869_184,
      ram_pct: 30.6,
      disk_used_bytes: 34_896_609_280,
      disk_total_bytes: 107_374_182_400,
      disk_pct: 32.5,
      nofile_soft: 65536,
      nofile_hard: 65536,
      open_fds: 412,
      open_checkpoints: 2,
      sqlite: {
        db_path: "data/poly_mm_ledger.sqlite3",
        file_size_bytes: 48_758_784,
        wal_size_bytes: 4_194_304,
        journal_mode: "WAL",
        integrity: "ok",
        page_count: 11904,
      },
      systemd: {
        service_name: "poly-mm-nautilus.service",
        active_state: "active",
        sub_state: "running",
        pid: 18492,
        memory_human: "612.4M",
        started_at: "2026-11-23 06:00:12 BJ",
        available: true,
        n_restarts: 0,
        recent_error_count: 0,
        memory_mb: 612.4,
        memory_high_mb: 1536,
        memory_max_mb: 2048,
      },
    },
    latency: getFallbackLatency(),
    daily_maintenance_config: {
      schedule_bj: "06:00 Asia/Shanghai",
      unclaimed_redeem_sweep: true,
      portfolio_rebalance: true,
      cold_telemetry_archive: true,
      sqlite_backup: true,
      env_audit: true,
    },
    maintenance_runs: [
      {
        run_id: 214,
        ts_bj: "2026-12-07 06:00:04",
        trigger: "cron-06:00",
        status: "OK",
        duration_sec: 14.2,
        redeemed_usdc: 184.5,
        redeemed_count: 3,
        tape_pruned: 21900,
        wallet_before_usdc: 9815.5,
        wallet_after_usdc: 10000.0,
        env_grade: "A+",
        env_score: 98,
      },
      {
        run_id: 213,
        ts_bj: "2026-12-06 06:00:03",
        trigger: "cron-06:00",
        status: "OK",
        duration_sec: 12.8,
        redeemed_usdc: 142.0,
        redeemed_count: 2,
        tape_pruned: 20650,
        wallet_before_usdc: 9673.5,
        wallet_after_usdc: 9815.5,
        env_grade: "A+",
        env_score: 98,
      },
      {
        run_id: 212,
        ts_bj: "2026-12-05 06:00:05",
        trigger: "cron-06:00",
        status: "OK",
        duration_sec: 16.4,
        redeemed_usdc: 219.75,
        redeemed_count: 4,
        tape_pruned: 19400,
        wallet_before_usdc: 9453.75,
        wallet_after_usdc: 9673.5,
        env_grade: "A",
        env_score: 95,
      },
      {
        run_id: 211,
        ts_bj: "2026-12-04 06:00:02",
        trigger: "manual",
        status: "OK",
        duration_sec: 11.9,
        redeemed_usdc: 64.0,
        redeemed_count: 1,
        tape_pruned: 18400,
        wallet_before_usdc: 9389.75,
        wallet_after_usdc: 9453.75,
        env_grade: "A+",
        env_score: 97,
      },
    ],
    reports: [
      {
        name: "portfolio_tearsheet_2026-12-07.html",
        title: "Full Fleet NautilusTrader Tearsheet (Dec 07)",
        size_bytes: 1_843_200,
        modified_bj: "2026-12-07 06:00",
      },
      {
        name: "pure_15m_flb_tearsheet.html",
        title: "Pure-15m-FLB Execution & PnL Tearsheet",
        strategy_id: "pure_15m_flb",
        size_bytes: 942_080,
        modified_bj: "2026-12-07 06:00",
      },
      {
        name: "twap_endgame_15m_tearsheet.html",
        title: "TWAP-Endgame 15m Convergence Tearsheet",
        strategy_id: "twap_endgame_15m",
        size_bytes: 896_512,
        modified_bj: "2026-12-07 06:00",
      },
    ],
  };
}

/** Deterministic pseudo 1m series for offline preview (seeded LCG walk). */
export function getFallbackBtcKlines(
  interval = "1m",
  limit = 240,
  endPrice = 48400
): BtcKlinesResponse {
  const stepByInterval: Record<string, number> = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
  };
  const stepMs = stepByInterval[interval] ?? 60_000;
  const endT = Math.floor(Date.now() / stepMs) * stepMs;
  let seed = 20261210;
  const next = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff - 0.5;
  };
  const closes: number[] = [];
  let price = endPrice;
  for (let i = 0; i < limit; i++) {
    closes.push(price);
    price = Math.max(1000, price * (1 + next() * 0.0012));
  }
  closes.reverse();
  const points: KlinePoint[] = closes.map((c, i) => {
    const o = i === 0 ? c : closes[i - 1];
    const spread = Math.abs(c - o) * 0.4 + endPrice * 0.0004;
    return {
      t: endT - (limit - 1 - i) * stepMs,
      o,
      h: Math.max(o, c) + spread * 0.5,
      l: Math.min(o, c) - spread * 0.5,
      c,
      v: 12 + Math.abs(next()) * 40,
    };
  });
  return { symbol: "BTCUSDT", interval, data_source: "offline", points };
}
