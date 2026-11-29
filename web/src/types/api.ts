export type TradeEnvironment = "live" | "shadow"
export type ExecutionKind = "Taker" | "Maker"

export interface Health {
  ok: boolean
  mode: "real_live" | "paper_readonly" | string
  pid: number
  accepting_new: boolean
}

export interface StatusSnapshot {
  mode?: string
  strategy_variant?: string
  service_mode?: string
  updated_at?: string
  started_at?: string
  elapsed_hours?: number
  accepting_new?: boolean
  symbols?: string[]
  enabled_symbols?: string[]
  summary?: Record<string, unknown>
  live_summary?: Record<string, unknown>
  runtime_config?: {
    updated_at?: string | null
    updated_by?: string | null
    reason?: string | null
  }
  [key: string]: unknown
}

export interface ParamSpec {
  kind: "float" | "int" | "bool" | "symbols"
  min: number | null
  max: number | null
  description: string
}

export type ParamValue = string | number | boolean | string[]

export interface ParamsResponse {
  specs: Record<string, ParamSpec>
  overrides: Record<string, ParamValue>
  effective: Record<string, ParamValue>
}

export interface StrategyStats {
  live?: Record<string, unknown>
  paper?: Record<string, unknown>
  inplay?: Record<string, unknown>
  maker?: Record<string, unknown>
}

export interface Strategy {
  strategy_id: string
  symbol: string
  enabled: boolean
  capabilities: { preopen: boolean; inplay_shadow: boolean; maker_shadow: boolean }
  params: {
    min_ev: number | null
    min_ask: number | null
    max_ask: number | null
    max_spread: number | null
    tick_buffer: number | null
    tilt_weight: number | null
    max_vol_shock: number | null
    allow_contrarian?: boolean | null
    stake_usdc: number | null
    max_order_usdc: number | null
    sizing_mode?: string
    fee_rate?: number | null
  }
  overrides: Record<string, ParamValue>
  profile?: Record<string, unknown> | null
  stats: StrategyStats
}

export interface LiveOrder {
  id: string
  sym: string
  side: "YES" | "NO" | string
  start: number
  end: number
  created: number | null
  decisionTs: number | null
  status: string
  req: number | null
  max: number | null
  feeRate: number | null
  fill: number | null
  shares: number | null
  price: number | null
  won: 0 | 1 | null
  pnl: number | null
  settled: number | null
  redeem: string | null
  pUp: number | null
  pSide: number | null
  ev: number | null
  action: string | null
  skip: string | null
  version: string
  model: string | number | null
  trainEnd: string | null
}

export interface PaperShadow {
  slug: string
  symbol: string
  start_epoch: number
  end_epoch: number
  evaluated_at: string
  side: string
  ask_price: number | null
  avg_fill_price: number | null
  stake_usdc: number | null
  expected_ev: number | null
  p_model: number | null
  won: 0 | 1 | null
  pnl_usdc: number | null
  settled_at: string | null
  version: string
  model: string | number | null
  trainEnd: string | null
}

export interface InplayTaker {
  slug: string
  symbol: string
  start_epoch: number
  end_epoch: number
  triggered_at: string
  module: string
  lead_side: string
  p_final: number | null
  expected_ev: number | null
  snipe_side: string
  snipe_shares: number | null
  snipe_stake_usdc: number | null
  snipe_avg_price: number | null
  fee_rate: number | null
  snipe_won: 0 | 1 | null
  snipe_pnl: number | null
  settled_at: string | null
  profile: string
}

export interface MakerShadow {
  slug: string
  tier: string
  symbol: string
  start_epoch: number
  end_epoch: number
  placed_at: string
  secs_left: number | null
  side: string
  p_fair: number | null
  best_bid: number | null
  best_ask: number | null
  limit_price: number | null
  shares: number | null
  stake_usdc: number | null
  fee_rate: number | null
  touched: number | boolean
  strict_filled: number | boolean
  filled_at: string | null
  min_seen_ask: number | null
  won: 0 | 1 | null
  pnl_strict_usdc: number | null
  pnl_touch_usdc: number | null
  settled_at: string | null
  cancelled: number | boolean
  cancel_reason: string | null
  profile: string
}

export interface ReportData {
  meta: {
    source: string
    exportedAt: string
    days: number
    decisionCount: number
    note: string
    versionNote: string
  }
  orders: LiveOrder[]
  decisions: Array<Record<string, unknown>>
  shadows: PaperShadow[]
  inplayTakers: InplayTaker[]
  makers: MakerShadow[]
}

export interface TradeRecord {
  key: string
  id: string
  environment: TradeEnvironment
  strategy: "PreOpen" | "InPlay"
  execution: ExecutionKind
  version: string
  model: string | null
  symbol: string
  side: string
  created: number
  windowStart: number
  windowEnd: number
  status: string
  filled: boolean
  won: 0 | 1 | null
  pnl: number | null
  stake: number | null
  requested: number | null
  price: number | null
  limitPrice: number | null
  shares: number | null
  probability: number | null
  ev: number | null
  feeRate: number | null
  settled: number | null
  redeem: string | null
  detail: string | null
}

export type StrategyPatch = {
  enabled?: boolean
  min_ev?: number
  min_ask?: number
  max_ask?: number
  max_spread?: number
  tick_buffer?: number
  tilt_weight?: number
  max_vol_shock?: number
  allow_contrarian?: boolean
  stake_usdc?: number
  max_order_usdc?: number
  reason?: string
}
