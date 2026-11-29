import type { LiveOrder, MakerShadow, ReportData } from "@/types/api"

export const T0 = Date.UTC(2026, 0, 1, 15, 0, 0)

export function liveOrder(id: string, patch: Partial<LiveOrder> = {}): LiveOrder {
  return {
    id,
    sym: "ETH",
    side: "YES",
    start: T0 - 300_000,
    end: T0,
    created: T0,
    decisionTs: T0 - 1000,
    status: "filled",
    req: 5,
    max: 0.51,
    feeRate: 0.01,
    fill: 5,
    shares: 10,
    price: 0.5,
    won: 1,
    pnl: 4.9,
    settled: T0 + 300_000,
    redeem: "redeemed",
    pUp: 0.6,
    pSide: 0.6,
    ev: 0.04,
    action: "TRADE",
    skip: null,
    version: "v3.8.1",
    model: 8,
    trainEnd: "2025-12-31T00:00:00Z",
    ...patch,
  }
}

export function maker(slug: string, patch: Partial<MakerShadow> = {}): MakerShadow {
  return {
    slug,
    tier: "d5c",
    symbol: "BTC",
    start_epoch: T0 / 1000,
    end_epoch: T0 / 1000 + 300,
    placed_at: new Date(T0).toISOString(),
    secs_left: 20,
    side: "NO",
    p_fair: 0.7,
    best_bid: 0.64,
    best_ask: 0.66,
    limit_price: 0.65,
    shares: 10,
    stake_usdc: 6.5,
    fee_rate: 0,
    touched: 0,
    strict_filled: 0,
    filled_at: null,
    min_seen_ask: null,
    won: null,
    pnl_strict_usdc: null,
    pnl_touch_usdc: null,
    settled_at: null,
    cancelled: 0,
    cancel_reason: null,
    profile: "universal",
    ...patch,
  }
}

export function emptyReport(): ReportData {
  return {
    meta: {
      source: "test ledgers",
      exportedAt: new Date(T0).toISOString(),
      days: 30,
      decisionCount: 0,
      note: "test",
      versionNote: "test",
    },
    orders: [],
    decisions: [],
    shadows: [],
    inplayTakers: [],
    makers: [],
  }
}
