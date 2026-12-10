"use client";

import * as React from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { KlinePoint } from "@/lib/types";
import { formatPrice, formatShares } from "@/lib/format";
import { useChartPalette } from "@/components/charts/chart-palette";

/** One strategy order action pinned to the BTC price chart. */
export interface BtcActionPoint {
  /** Fill timestamp, epoch ms (UTC). */
  ts: number;
  /** Spot mid at fill (annotation Y); falls back to interpolated close. */
  price: number;
  strategyId: string;
  strategyLabel: string;
  outcome: string;
  intent: string;
  liquidity: string;
  /** Polymarket fill price (0–1). */
  fillPrice: number;
  shares: number;
  /** Strategy colour assigned by the parent (filter list dot). */
  color: string;
}

type ActionCategory = "build" | "tp" | "sl";

function actionCategory(intent: string): ActionCategory {
  const u = (intent || "").toUpperCase();
  if (u.includes("TP")) return "tp";
  if (u.includes("SL")) return "sl";
  return "build";
}

function formatBjTime(ts: number): string {
  return new Date(ts).toLocaleTimeString("zh-CN", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "Asia/Shanghai",
  });
}

function formatBjFull(ts: number): string {
  const d = new Date(ts + 8 * 3600 * 1000);
  const pad = (v: number) => String(v).padStart(2, "0");
  return `${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
}

interface ChartActionDatum extends BtcActionPoint {
  t: number;
  c: number;
}

function circleShape(props: {
  cx?: number;
  cy?: number;
  payload?: ChartActionDatum;
}) {
  const { cx = 0, cy = 0, payload } = props;
  return (
    <circle
      cx={cx}
      cy={cy}
      r={4}
      fill={payload?.color ?? "#94a3b8"}
      stroke="var(--card)"
      strokeWidth={1.2}
    />
  );
}

function diamondShape(props: {
  cx?: number;
  cy?: number;
  payload?: ChartActionDatum;
}) {
  const { cx = 0, cy = 0, payload } = props;
  const r = 5;
  return (
    <path
      d={`M ${cx} ${cy - r} L ${cx + r} ${cy} L ${cx} ${cy + r} L ${cx - r} ${cy} Z`}
      fill={payload?.color ?? "#94a3b8"}
      stroke="var(--card)"
      strokeWidth={1.2}
    />
  );
}

function triangleShape(props: {
  cx?: number;
  cy?: number;
  payload?: ChartActionDatum;
}) {
  const { cx = 0, cy = 0, payload } = props;
  const r = 5;
  return (
    <path
      d={`M ${cx} ${cy - r} L ${cx + r} ${cy + r * 0.8} L ${cx - r} ${cy + r * 0.8} Z`}
      fill={payload?.color ?? "#94a3b8"}
      stroke="var(--card)"
      strokeWidth={1.2}
    />
  );
}

interface TooltipEntry {
  payload?: ChartActionDatum & Partial<KlinePoint>;
}

function ChartTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: TooltipEntry[];
}) {
  if (!active || !payload || payload.length === 0) return null;
  const action = payload.find((p) => p.payload?.strategyId)?.payload;
  if (action) {
    const isUp = action.outcome.toUpperCase() === "UP";
    return (
      <div className="max-w-[260px] rounded-xl border border-border bg-popover/95 px-3 py-2.5 text-xs shadow-xl backdrop-blur-md">
        <div className="mb-1.5 flex items-center gap-1.5">
          <span
            className="inline-block h-2 w-2 rounded-full"
            style={{ backgroundColor: action.color }}
          />
          <span className="font-medium text-foreground">
            {action.strategyLabel}
          </span>
        </div>
        <div className="space-y-1 font-mono tabular-nums">
          <div className="flex items-center justify-between gap-5">
            <span className="text-muted-foreground">时间（北京）</span>
            <span className="text-foreground">{formatBjFull(action.ts)}</span>
          </div>
          <div className="flex items-center justify-between gap-5">
            <span className="text-muted-foreground">方向 / 意图</span>
            <span
              className={
                isUp
                  ? "text-emerald-600 dark:text-emerald-400"
                  : "text-rose-600 dark:text-rose-400"
              }
            >
              {action.outcome} · {action.intent || "BUILD"}
            </span>
          </div>
          <div className="flex items-center justify-between gap-5">
            <span className="text-muted-foreground">成交价 / 股数</span>
            <span className="text-foreground">
              {formatPrice(action.fillPrice)} · {formatShares(action.shares, 1)}
            </span>
          </div>
          <div className="flex items-center justify-between gap-5">
            <span className="text-muted-foreground">现货中价</span>
            <span className="text-foreground">{formatPrice(action.price)}</span>
          </div>
          <div className="text-muted-foreground">{action.liquidity}</div>
        </div>
      </div>
    );
  }
  const candle = payload[0]?.payload as Partial<KlinePoint> | undefined;
  if (!candle || candle.t === undefined) return null;
  return (
    <div className="rounded-xl border border-border bg-popover/95 px-3 py-2.5 text-xs shadow-xl backdrop-blur-md">
      <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
        {formatBjFull(candle.t)}（北京）
      </div>
      <div className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono tabular-nums">
        <span className="text-muted-foreground">开</span>
        <span className="text-right text-foreground">{formatPrice(candle.o)}</span>
        <span className="text-muted-foreground">高</span>
        <span className="text-right text-foreground">{formatPrice(candle.h)}</span>
        <span className="text-muted-foreground">低</span>
        <span className="text-right text-foreground">{formatPrice(candle.l)}</span>
        <span className="text-muted-foreground">收</span>
        <span className="text-right text-foreground">{formatPrice(candle.c)}</span>
      </div>
    </div>
  );
}

export interface BtcPriceChartProps {
  klines: KlinePoint[];
  actions: BtcActionPoint[];
  height?: number;
}

export function BtcPriceChart({ klines, actions, height = 340 }: BtcPriceChartProps) {
  const palette = useChartPalette();
  const gradientId = React.useId().replace(/:/g, "");

  const { build, tp, sl, lines5m, lines15m } = React.useMemo(() => {
    const build: ChartActionDatum[] = [];
    const tp: ChartActionDatum[] = [];
    const sl: ChartActionDatum[] = [];
    for (const a of actions) {
      const datum: ChartActionDatum = { ...a, t: a.ts, c: a.price };
      const cat = actionCategory(a.intent);
      if (cat === "tp") tp.push(datum);
      else if (cat === "sl") sl.push(datum);
      else build.push(datum);
    }
    const lines5m: number[] = [];
    const lines15m: number[] = [];
    if (klines.length > 0) {
      const t0 = klines[0].t;
      const t1 = klines[klines.length - 1].t;
      const step = 5 * 60 * 1000;
      for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
        if (t % (15 * 60 * 1000) === 0) lines15m.push(t);
        else lines5m.push(t);
      }
    }
    return { build, tp, sl, lines5m, lines15m };
  }, [actions, klines]);

  if (!klines || klines.length === 0) {
    return (
      <div
        style={{ height }}
        className="flex items-center justify-center rounded-lg border border-dashed border-border/80 bg-muted/20 text-xs text-muted-foreground font-mono"
      >
        暂无 BTC 行情序列
      </div>
    );
  }

  const lastClose = klines[klines.length - 1].c;
  const firstClose = klines[0].c;
  const strokeColor = lastClose >= firstClose ? palette.up : palette.down;

  return (
    <div>
      <div style={{ width: "100%", height }}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart
            data={klines}
            margin={{ top: 10, right: 14, left: 0, bottom: 0 }}
          >
            <defs>
              <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={strokeColor} stopOpacity={0.22} />
                <stop offset="85%" stopColor={strokeColor} stopOpacity={0.02} />
                <stop offset="100%" stopColor={strokeColor} stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid
              strokeDasharray="3 3"
              vertical={false}
              stroke={palette.grid}
            />
            <XAxis
              dataKey="t"
              type="number"
              scale="time"
              domain={["dataMin", "dataMax"]}
              tickLine={false}
              axisLine={false}
              minTickGap={48}
              tickFormatter={(v: number) => formatBjTime(v)}
              tick={{
                fill: palette.axis,
                fontSize: 10,
                fontFamily: "var(--font-jetbrains-mono), monospace",
              }}
            />
            <YAxis
              dataKey="c"
              type="number"
              domain={[
                (dataMin: number) => Math.floor(dataMin * 0.9993),
                (dataMax: number) => Math.ceil(dataMax * 1.0007),
              ]}
              orientation="right"
              tickLine={false}
              axisLine={false}
              width={64}
              tickFormatter={(v: number) => `$${v.toLocaleString("en-US", { maximumFractionDigits: 0 })}`}
              tick={{
                fill: palette.axis,
                fontSize: 10,
                fontFamily: "var(--font-jetbrains-mono), monospace",
              }}
            />
            {lines5m.map((t) => (
              <ReferenceLine
                key={`w5-${t}`}
                x={t}
                stroke={palette.axis}
                strokeOpacity={0.22}
                strokeDasharray="2 4"
              />
            ))}
            {lines15m.map((t) => (
              <ReferenceLine
                key={`w15-${t}`}
                x={t}
                stroke={palette.axis}
                strokeOpacity={0.55}
                strokeDasharray="6 3"
              />
            ))}
            <Tooltip
              content={<ChartTooltip />}
              cursor={{ stroke: palette.axis, strokeOpacity: 0.3 }}
            />
            <Area
              type="monotone"
              dataKey="c"
              stroke={strokeColor}
              strokeWidth={1.75}
              fill={`url(#${gradientId})`}
              dot={false}
              activeDot={{
                r: 3.5,
                strokeWidth: 1.5,
                stroke: strokeColor,
                fill: "var(--card)",
              }}
              isAnimationActive={false}
            />
            <Scatter data={build} isAnimationActive={false} shape={circleShape} />
            <Scatter data={tp} isAnimationActive={false} shape={diamondShape} />
            <Scatter data={sl} isAnimationActive={false} shape={triangleShape} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-muted-foreground">
        <span>
          <span className="text-foreground">●</span> 建仓 BUILD
        </span>
        <span>
          <span className="text-foreground">◆</span> 止盈锁 TP_LOCK
        </span>
        <span>
          <span className="text-foreground">▲</span> 止损 SOFT/HARD_SL
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-0 w-4 border-t border-dashed border-muted-foreground/50" />
          5m 窗口界线
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-0 w-4 border-t-2 border-dashed border-muted-foreground/70" />
          15m 窗口界线
        </span>
        <span className="ml-auto font-mono tabular-nums">
          {actions.length} 笔标注
        </span>
      </div>
    </div>
  );
}
