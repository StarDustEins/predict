import type {
  LiveOrder,
  ReportData,
  TradeEnvironment,
  TradeRecord,
} from "@/types/api"

export interface TradeMetrics {
  attempts: number
  fills: number
  settled: number
  pending: number
  wins: number
  losses: number
  rejected: number
  pnl: number
  stake: number
  grossWin: number
  grossLoss: number
  winRate: number | null
  roi: number | null
  fillRate: number | null
  maxDrawdown: number
  profitFactor: number | null
  averagePnl: number | null
}

export interface MetricGroup {
  name: string
  records: TradeRecord[]
  metrics: TradeMetrics
}

function time(value: string | null, fallback: number) {
  if (!value) return fallback
  const parsed = Date.parse(value)
  return Number.isFinite(parsed) ? parsed : fallback
}

function nullableNumber(value: number | null | undefined) {
  return typeof value === "number" && Number.isFinite(value) ? value : null
}

function won(value: unknown): 0 | 1 | null {
  return value === 0 || value === 1 ? value : null
}

function liveRecord(order: LiveOrder): TradeRecord {
  const status = order.status.toLowerCase()
  const filled = status === "filled" || status === "partial"
  const created = order.created ?? order.decisionTs ?? order.start
  return {
    key: `live:${order.id}`,
    id: order.id,
    environment: "live",
    strategy: "PreOpen",
    execution: "Taker",
    version: order.version || "unknown",
    model: order.model === null ? null : String(order.model),
    symbol: order.sym,
    side: order.side,
    created,
    windowStart: order.start,
    windowEnd: order.end,
    status,
    filled,
    won: won(order.won),
    pnl: nullableNumber(order.pnl),
    stake: nullableNumber(order.fill),
    requested: nullableNumber(order.req),
    price: nullableNumber(order.price),
    limitPrice: nullableNumber(order.max),
    shares: nullableNumber(order.shares),
    probability: nullableNumber(order.pSide),
    ev: nullableNumber(order.ev),
    feeRate: nullableNumber(order.feeRate),
    settled: order.settled,
    redeem: order.redeem,
    detail: order.skip || order.action,
  }
}

export function normalizeReport(data: ReportData): TradeRecord[] {
  const live = data.orders.map(liveRecord)
  const preopen: TradeRecord[] = data.shadows.map((order) => {
    const start = order.start_epoch * 1000
    return {
      key: `shadow:preopen:${order.slug}`,
      id: order.slug,
      environment: "shadow",
      strategy: "PreOpen",
      execution: "Taker",
      version: order.version || "unknown",
      model: order.model === null ? null : String(order.model),
      symbol: order.symbol,
      side: order.side,
      created: time(order.evaluated_at, start),
      windowStart: start,
      windowEnd: order.end_epoch * 1000,
      status: "shadow",
      filled: true,
      won: won(order.won),
      pnl: nullableNumber(order.pnl_usdc),
      stake: nullableNumber(order.stake_usdc),
      requested: nullableNumber(order.stake_usdc),
      price: nullableNumber(order.avg_fill_price ?? order.ask_price),
      limitPrice: nullableNumber(order.ask_price),
      shares: null,
      probability:
        order.p_model === null
          ? null
          : order.side === "YES"
            ? order.p_model
            : 1 - order.p_model,
      ev: nullableNumber(order.expected_ev),
      feeRate: null,
      settled: order.settled_at ? time(order.settled_at, 0) : null,
      redeem: null,
      detail: order.trainEnd ? `模型训练截止 ${order.trainEnd}` : null,
    }
  })
  const inplay: TradeRecord[] = data.inplayTakers.map((order) => {
    const start = order.start_epoch * 1000
    return {
      key: `shadow:inplay:${order.slug}`,
      id: order.slug,
      environment: "shadow",
      strategy: "InPlay",
      execution: "Taker",
      version: `${order.profile} · ${order.module}`,
      model: null,
      symbol: order.symbol,
      side: order.snipe_side,
      created: time(order.triggered_at, start),
      windowStart: start,
      windowEnd: order.end_epoch * 1000,
      status: "shadow",
      filled: true,
      won: won(order.snipe_won),
      pnl: nullableNumber(order.snipe_pnl),
      stake: nullableNumber(order.snipe_stake_usdc),
      requested: nullableNumber(order.snipe_stake_usdc),
      price: nullableNumber(order.snipe_avg_price),
      limitPrice: null,
      shares: nullableNumber(order.snipe_shares),
      probability:
        order.p_final === null
          ? null
          : order.snipe_side === order.lead_side
            ? order.p_final
            : 1 - order.p_final,
      ev: nullableNumber(order.expected_ev),
      feeRate: nullableNumber(order.fee_rate),
      settled: order.settled_at ? time(order.settled_at, 0) : null,
      redeem: null,
      detail: `领先方向 ${order.lead_side}`,
    }
  })
  const makers: TradeRecord[] = data.makers.map((order) => {
    const start = order.start_epoch * 1000
    const filled = Number(order.strict_filled) === 1
    return {
      key: `shadow:maker:${order.slug}:${order.tier}`,
      id: order.slug,
      environment: "shadow",
      strategy: "InPlay",
      execution: "Maker",
      version: `${order.profile} · ${order.tier}`,
      model: order.tier,
      symbol: order.symbol,
      side: order.side,
      created: time(order.placed_at, start),
      windowStart: start,
      windowEnd: order.end_epoch * 1000,
      status: Number(order.cancelled) === 1
        ? "cancelled"
        : filled
          ? "strict_filled"
          : Number(order.touched) === 1
            ? "touched"
            : "not_filled",
      filled,
      won: filled ? won(order.won) : null,
      pnl: filled ? nullableNumber(order.pnl_strict_usdc) : null,
      stake: nullableNumber(order.stake_usdc),
      requested: nullableNumber(order.stake_usdc),
      price: nullableNumber(order.limit_price),
      limitPrice: nullableNumber(order.limit_price),
      shares: nullableNumber(order.shares),
      probability: nullableNumber(order.p_fair),
      ev: null,
      feeRate: nullableNumber(order.fee_rate),
      settled: order.settled_at ? time(order.settled_at, 0) : null,
      redeem: null,
      detail: order.cancel_reason || `剩余 ${order.secs_left ?? "—"} 秒挂单`,
    }
  })
  return [...live, ...preopen, ...inplay, ...makers]
}

export function recordsForEnvironment(records: TradeRecord[], environment: TradeEnvironment) {
  return records.filter((record) => record.environment === environment)
}

export function metricsFor(records: TradeRecord[]): TradeMetrics {
  const fills = records.filter((record) => record.filled)
  const settled = fills.filter((record) => record.won !== null)
  const wins = settled.filter((record) => record.won === 1)
  const losses = settled.filter((record) => record.won === 0)
  const pnl = fills.reduce((sum, record) => sum + (record.pnl ?? 0), 0)
  const stake = fills.reduce((sum, record) => sum + (record.stake ?? 0), 0)
  const grossWin = wins.reduce((sum, record) => sum + Math.max(0, record.pnl ?? 0), 0)
  const grossLoss = losses.reduce((sum, record) => sum + Math.min(0, record.pnl ?? 0), 0)

  let equity = 0
  let peak = 0
  let maxDrawdown = 0
  for (const record of [...fills].sort((a, b) => a.created - b.created)) {
    equity += record.pnl ?? 0
    peak = Math.max(peak, equity)
    maxDrawdown = Math.min(maxDrawdown, equity - peak)
  }

  return {
    attempts: records.length,
    fills: fills.length,
    settled: settled.length,
    pending: fills.length - settled.length,
    wins: wins.length,
    losses: losses.length,
    rejected: records.length - fills.length,
    pnl,
    stake,
    grossWin,
    grossLoss,
    winRate: settled.length ? wins.length / settled.length : null,
    roi: stake ? pnl / stake : null,
    fillRate: records.length ? fills.length / records.length : null,
    maxDrawdown,
    profitFactor: grossLoss < 0 ? grossWin / Math.abs(grossLoss) : null,
    averagePnl: settled.length
      ? settled.reduce((sum, record) => sum + (record.pnl ?? 0), 0) / settled.length
      : null,
  }
}

export interface EquityPoint {
  ts: number
  cumulative: number
  pnl: number
  record: TradeRecord
}

export function cumulativeSeries(records: TradeRecord[]): EquityPoint[] {
  let cumulative = 0
  return records
    .filter((record) => record.filled && record.pnl !== null)
    .sort((a, b) => a.created - b.created || a.key.localeCompare(b.key))
    .map((record) => {
      cumulative += record.pnl ?? 0
      return { ts: record.created, cumulative, pnl: record.pnl ?? 0, record }
    })
}

function dayKey(ts: number) {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Shanghai",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).formatToParts(new Date(ts))
  const value = (type: Intl.DateTimeFormatPartTypes) =>
    parts.find((part) => part.type === type)?.value ?? ""
  return `${value("year")}-${value("month")}-${value("day")}`
}

export interface DailyMetric {
  day: string
  attempts: number
  fills: number
  wins: number
  losses: number
  pnl: number
  stake: number
}

export function dailySeries(records: TradeRecord[]): DailyMetric[] {
  const groups = new Map<string, TradeRecord[]>()
  for (const record of records) {
    const day = dayKey(record.created)
    groups.set(day, [...(groups.get(day) ?? []), record])
  }
  return [...groups.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([day, rows]) => {
      const metrics = metricsFor(rows)
      return {
        day,
        attempts: metrics.attempts,
        fills: metrics.fills,
        wins: metrics.wins,
        losses: metrics.losses,
        pnl: metrics.pnl,
        stake: metrics.stake,
      }
    })
}

export function groupMetrics(
  records: TradeRecord[],
  key: "symbol" | "version" | "strategy",
): MetricGroup[] {
  const groups = new Map<string, TradeRecord[]>()
  for (const record of records) {
    const name = key === "version"
      ? `${record.strategy} · ${record.version}`
      : record[key]
    groups.set(name, [...(groups.get(name) ?? []), record])
  }
  return [...groups.entries()]
    .map(([name, rows]) => ({ name, records: rows, metrics: metricsFor(rows) }))
    .sort((a, b) => b.metrics.pnl - a.metrics.pnl || a.name.localeCompare(b.name))
}

export function tradeStatus(record: TradeRecord) {
  if (!record.filled) {
    if (record.status === "cancelled") return { label: "已撤单", tone: "muted" as const }
    if (record.status === "touched") return { label: "仅触价", tone: "warning" as const }
    return { label: "未成交", tone: "muted" as const }
  }
  if (record.won === 1) return { label: record.environment === "live" ? "盈利" : "影子盈利", tone: "positive" as const }
  if (record.won === 0) return { label: record.environment === "live" ? "亏损" : "影子亏损", tone: "negative" as const }
  return { label: "待结算", tone: "warning" as const }
}

function csvCell(value: unknown) {
  const text = value === null || value === undefined ? "" : String(value)
  // Spreadsheet formulas are data here, never executable spreadsheet content.
  const safe = typeof value === "string" && /^\s*[=+\-@]/.test(text) ? `'${text}` : text
  return `"${safe.replaceAll('"', '""')}"`
}

export function tradesToCsv(records: TradeRecord[]) {
  const header = ["时间戳", "环境", "策略", "执行", "版本", "订单ID", "标的", "方向", "状态", "成交价", "投入USDC", "实现盈亏USDC", "概率", "EV"]
  const rows = records.map((record) => [
    new Date(record.created).toISOString(),
    record.environment,
    record.strategy,
    record.execution,
    record.version,
    record.id,
    record.symbol,
    record.side,
    tradeStatus(record).label,
    record.price,
    record.stake,
    record.pnl,
    record.probability,
    record.ev,
  ])
  return `﻿${[header, ...rows].map((row) => row.map(csvCell).join(",")).join("\r\n")}`
}
