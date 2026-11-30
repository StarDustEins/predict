export type Mode = "paper" | "live"

export interface Strategy {
  name: string
  symbol: string
  horizon_min: number
  kind: string
  enabled: boolean
  live: boolean
  taker: boolean
  maker: boolean
  stake_usd: number
  live_clip_usd: number | null
}

export interface Notifications {
  enabled: boolean
  digest_minutes: number
  no_order: boolean
}

export interface Stats {
  records: number
  wins: number
  win_rate: number
  pnl_usd: number
  spent_usd: number
  roi: number
  max_drawdown_usd: number
}

export interface StrategyStats extends Stats {
  strategy: string
}

export interface Overview {
  fingerprint: string
  strategies: Strategy[]
  notifications: Notifications
  stats: Stats
  strategy_stats: StrategyStats[]
  service: { running: boolean; pid: number | null }
  warnings: string[]
}

export interface MarketWindow {
  slug: string
  start_ts: number
  end_ts: number
  ticks: number
}

export interface Candle {
  time: number
  open: number
  high: number
  low: number
  close: number
  ticks: number
}

export interface Decision {
  time: number
  category: string
  event: string
  side: string
  detail: string
  order_price: number | null
  spot_now: number | null
}

export interface LogEvent {
  ts: number
  slug: string
  category: string
  event: string
  side: string
  price: number | null
  detail: string
}

export interface StrategyLog {
  events: LogEvent[]
  warnings: string[]
}

export interface MarketData {
  windows: MarketWindow[]
  slug?: string
  candles: Candle[]
  decisions: Decision[]
  latest?: { spot_now: number; p_model: number | null } | null
  warnings: string[]
}
