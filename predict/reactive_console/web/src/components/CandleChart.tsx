import { useEffect, useRef } from "react"
import {
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts"
import type { Candle, Decision } from "../types"

const categoryColors: Record<string, string> = {
  Taker: "#60a5fa",
  Maker: "#34d399",
  "跳过": "#f59e0b",
  "其他": "#a78bfa",
}

const timeFormatter = new Intl.DateTimeFormat("zh-CN", {
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
  timeZone: "UTC",
})

export function CandleChart({ candles, decisions }: { candles: Candle[]; decisions: Decision[] }) {
  const container = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!container.current || candles.length === 0) return
    const chart = createChart(container.current, {
      autoSize: true,
      height: 320,
      layout: {
        background: { type: ColorType.Solid, color: "transparent" },
        textColor: "#9aa79e",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "#202a23" },
        horzLines: { color: "#202a23" },
      },
      rightPriceScale: { borderColor: "#29352d" },
      timeScale: {
        borderColor: "#29352d",
        timeVisible: true,
        secondsVisible: true,
        tickMarkFormatter: (time: Time) => timeFormatter.format(Number(time) * 1000),
      },
      localization: {
        timeFormatter: (time: UTCTimestamp) => timeFormatter.format(Number(time) * 1000),
      },
      crosshair: {
        vertLine: { color: "#68796d", labelBackgroundColor: "#354239" },
        horzLine: { color: "#68796d", labelBackgroundColor: "#354239" },
      },
    })
    const series = chart.addSeries(CandlestickSeries, {
      upColor: "#34d399",
      downColor: "#f87171",
      wickUpColor: "#34d399",
      wickDownColor: "#f87171",
      borderVisible: false,
      priceLineColor: "#68796d",
    })
    series.setData(candles.map((candle) => ({
      ...candle,
      time: candle.time as UTCTimestamp,
    })))
    const groups = new Map<string, {
      time: UTCTimestamp; up: boolean; category: string; events: string[]
    }>()
    for (const decision of decisions) {
      const nearest = candles.reduce((best, candle) =>
        Math.abs(candle.time - decision.time) < Math.abs(best.time - decision.time) ? candle : best,
      )
      const up = decision.side === "UP" || decision.side === "YES"
      const key = `${nearest.time}-${up}-${decision.category}`
      const group = groups.get(key) ?? {
        time: nearest.time as UTCTimestamp, up, category: decision.category, events: [],
      }
      group.events.push(decision.event)
      groups.set(key, group)
    }
    const markers: SeriesMarker<UTCTimestamp>[] = [...groups.values()].map((group) => ({
      time: group.time,
      position: group.up ? "belowBar" : "aboveBar",
      shape: group.category === "跳过" ? "circle" : group.up ? "arrowUp" : "arrowDown",
      color: categoryColors[group.category] ?? categoryColors["其他"],
      text: group.events.length > 1 ? `×${group.events.length}` : undefined,
      size: 1,
    }))
    createSeriesMarkers(series, markers)
    chart.timeScale().fitContent()
    return () => chart.remove()
  }, [candles, decisions])

  return <div ref={container} className="h-[320px] w-full" aria-label="现货 K 线与策略决策图" />
}
