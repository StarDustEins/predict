import { describe, expect, it } from "vitest"
import {
  cumulativeSeries,
  dailySeries,
  groupMetrics,
  metricsFor,
  normalizeReport,
  tradeStatus,
  tradesToCsv,
} from "./metrics"
import { emptyReport, liveOrder, maker, T0 } from "@/test/fixtures"

describe("trading metrics", () => {
  it("separates unsettled and unfilled orders from win-rate accounting", () => {
    const report = emptyReport()
    report.orders = [
      liveOrder("win", { created: T0, pnl: 4.9, won: 1 }),
      liveOrder("loss", { created: T0 + 1000, pnl: -5, won: 0 }),
      liveOrder("pending", { created: T0 + 2000, pnl: null, won: null, settled: null }),
      liveOrder("rejected", { created: T0 + 3000, status: "rejected", pnl: null, won: null, fill: null, price: null, shares: null }),
    ]
    const metrics = metricsFor(normalizeReport(report))
    expect(metrics).toMatchObject({
      attempts: 4,
      fills: 3,
      settled: 2,
      pending: 1,
      rejected: 1,
      wins: 1,
      losses: 1,
      stake: 15,
      winRate: 0.5,
      maxDrawdown: -5,
    })
    expect(metrics.pnl).toBeCloseTo(-0.1)
    expect(metrics.roi).toBeCloseTo(-0.1 / 15)
    expect(cumulativeSeries(normalizeReport(report))).toHaveLength(2)
  })

  it("uses only strict Maker fills and never imports touch PnL", () => {
    const report = emptyReport()
    report.makers = [
      maker("touch", { touched: 1, pnl_touch_usdc: 100 }),
      maker("filled", { strict_filled: 1, won: 1, pnl_strict_usdc: 3, pnl_touch_usdc: 3 }),
      maker("cancelled", { cancelled: 1, cancel_reason: "tail cutoff" }),
    ]
    const records = normalizeReport(report)
    const metrics = metricsFor(records)
    expect(metrics).toMatchObject({ attempts: 3, fills: 1, wins: 1, pnl: 3, rejected: 2 })
    expect(records.map(tradeStatus).map((status) => status.label)).toEqual(["仅触价", "影子盈利", "已撤单"])
  })

  it("groups days in UTC+8 and produces stable symbol aggregates", () => {
    const report = emptyReport()
    report.orders = [
      liveOrder("day-one", { created: Date.UTC(2026, 0, 1, 15, 30), pnl: 1 }),
      liveOrder("day-two", { created: Date.UTC(2026, 0, 1, 16, 30), pnl: 2, sym: "BTC" }),
    ]
    const records = normalizeReport(report)
    expect(dailySeries(records).map((row) => row.day)).toEqual(["2026-01-01", "2026-01-02"])
    expect(groupMetrics(records, "symbol").map((row) => row.name)).toEqual(["BTC", "ETH"])
  })

  it("returns empty metrics without inventing a zero-percent win rate", () => {
    const metrics = metricsFor([])
    expect(metrics.winRate).toBeNull()
    expect(metrics.roi).toBeNull()
    expect(metrics.pnl).toBe(0)
  })

  it("escapes CSV cells and neutralizes spreadsheet formulas", () => {
    const record = normalizeReport({ ...emptyReport(), orders: [liveOrder("quoted,\"id\"", { version: "=HYPERLINK()" })] })[0]
    const csv = tradesToCsv([record])
    expect(csv).toContain("'=HYPERLINK()")
    expect(csv).toContain('"quoted,""id"""')
    expect(csv.startsWith("﻿")).toBe(true)
  })
})
