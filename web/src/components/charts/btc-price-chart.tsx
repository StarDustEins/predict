"use client";

import * as React from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Customized,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  XAxis,
  YAxis,
} from "recharts";
import type { KlinePoint } from "@/lib/types";
import { formatPrice, formatShares, pnlColorClass } from "@/lib/format";
import { useChartPalette } from "@/components/charts/chart-palette";

/** One strategy order (fill) pinned to the BTC price chart. */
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
  /** Settled window winner (UP/DN) for this fill's condition, if settled. */
  windowWinner?: string;
  /** Settled window net PnL (USDC) for this fill's condition, if settled. */
  windowPnl?: number | null;
}

function formatBjTime(ts: number, showDate = false): string {
  const d = new Date(ts + 8 * 3600 * 1000);
  const pad = (v: number) => String(v).padStart(2, "0");
  if (showDate) {
    return `${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
  }
  return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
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

interface PlotOffset {
  left: number;
  top: number;
  width: number;
  height: number;
}

/**
 * Captures the chart plot-area offset from recharts (via Customized) so the
 * order stems can be drawn in an SVG overlay aligned to the price scale.
 * Reports only when the geometry actually changes (avoids render loops).
 */
function MetricsCapture(
  props: Record<string, unknown> & {
    offset?: PlotOffset;
    onOffset?: (o: PlotOffset) => void;
  }
) {
  const { offset, onOffset } = props;
  const lastRef = React.useRef<PlotOffset | null>(null);
  React.useEffect(() => {
    if (!offset || !onOffset) return;
    const prev = lastRef.current;
    if (
      prev &&
      prev.left === offset.left &&
      prev.top === offset.top &&
      prev.width === offset.width &&
      prev.height === offset.height
    ) {
      return;
    }
    lastRef.current = offset;
    onOffset(offset);
  });
  return null;
}

type PredictionResult = "win" | "loss" | "pending";

function predictionResult(action: {
  outcome: string;
  windowWinner?: string;
}): PredictionResult {
  if (!action.windowWinner) return "pending";
  return action.outcome.toUpperCase() === action.windowWinner.toUpperCase()
    ? "win"
    : "loss";
}

function actionShape(props: {
  cx?: number;
  cy?: number;
  payload?: ChartActionDatum;
}) {
  const { cx = 0, cy = 0, payload } = props;
  const color = payload?.color ?? "#94a3b8";
  const res = payload ? predictionResult(payload) : "pending";
  if (res === "win") {
    return (
      <g>
        <circle
          cx={cx}
          cy={cy}
          r={6}
          fill="rgba(34, 197, 94, 0.16)"
          stroke="#22c55e"
          strokeWidth={1.75}
        />
        <circle cx={cx} cy={cy} r={3.3} fill={color} />
      </g>
    );
  }
  if (res === "loss") {
    const d = 2.6;
    return (
      <g>
        <circle
          cx={cx}
          cy={cy}
          r={6}
          fill="rgba(244, 63, 94, 0.16)"
          stroke="#f43f5e"
          strokeWidth={1.75}
        />
        <circle cx={cx} cy={cy} r={3} fill={color} fillOpacity={0.65} />
        <line
          x1={cx - d}
          y1={cy - d}
          x2={cx + d}
          y2={cy + d}
          stroke="#f43f5e"
          strokeWidth={1.8}
          strokeLinecap="round"
        />
        <line
          x1={cx + d}
          y1={cy - d}
          x2={cx - d}
          y2={cy + d}
          stroke="#f43f5e"
          strokeWidth={1.8}
          strokeLinecap="round"
        />
      </g>
    );
  }
  return (
    <circle
      cx={cx}
      cy={cy}
      r={4.5}
      fill="var(--card)"
      stroke={color}
      strokeWidth={1.75}
    />
  );
}

/** Nearest action by timestamp (actions are sorted ascending by ts). */
function nearestAction(
  actions: BtcActionPoint[],
  ts: number
): BtcActionPoint | null {
  if (actions.length === 0) return null;
  let lo = 0;
  let hi = actions.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (actions[mid].ts < ts) lo = mid + 1;
    else hi = mid;
  }
  const right = actions[lo];
  const left = actions[lo - 1];
  if (!left) return right;
  if (!right) return left;
  return ts - left.ts <= right.ts - ts ? left : right;
}

function ActionTooltip({ action }: { action: BtcActionPoint }) {
  const isUp = action.outcome.toUpperCase() === "UP";
  const settled = Boolean(action.windowWinner);
  const boughtRight =
    settled &&
    action.outcome.toUpperCase() === (action.windowWinner ?? "").toUpperCase();
  return (
    <div className="w-[268px] rounded-xl border border-border bg-popover/95 px-3 py-2.5 text-xs shadow-xl backdrop-blur-md">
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
          <span className="text-muted-foreground">下单（北京）</span>
          <span className="text-foreground">{formatBjFull(action.ts)}</span>
        </div>
        <div className="flex items-center justify-between gap-5">
          <span className="text-muted-foreground">买入</span>
          <span
            className={
              isUp
                ? "text-emerald-600 dark:text-emerald-400"
                : "text-rose-600 dark:text-rose-400"
            }
          >
            {action.outcome} @{formatPrice(action.fillPrice)} ×{" "}
            {formatShares(action.shares, 1)}
          </span>
        </div>
        {settled ? (
          <div className="flex items-center justify-between gap-5 border-t border-border/60 pt-1">
            <span className="text-muted-foreground">结果</span>
            <span className="whitespace-nowrap">
              赢家 {action.windowWinner}
              {action.windowPnl !== null && action.windowPnl !== undefined ? (
                <span className={pnlColorClass(action.windowPnl)}>
                  {" "}
                  · 本窗 {action.windowPnl >= 0 ? "+" : ""}$
                  {action.windowPnl.toFixed(2)}
                </span>
              ) : null}
              {` · ${boughtRight ? "买对" : "买错"}`}
            </span>
          </div>
        ) : (
          <div className="flex items-center justify-between gap-5 border-t border-border/60 pt-1">
            <span className="text-muted-foreground">结果</span>
            <span className="text-muted-foreground">未结算</span>
          </div>
        )}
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
  const wrapRef = React.useRef<HTMLDivElement | null>(null);
  const [hovered, setHovered] = React.useState<{
    action: BtcActionPoint;
    x: number;
    y: number;
  } | null>(null);

  const [plotOffset, setPlotOffset] = React.useState<PlotOffset | null>(null);
  const handlePlotOffset = React.useCallback((o: PlotOffset) => {
    setPlotOffset((prev) =>
      prev &&
      prev.left === o.left &&
      prev.top === o.top &&
      prev.width === o.width &&
      prev.height === o.height
        ? prev
        : o
    );
  }, []);

  const {
    points,
    linesMinor,
    linesMajor,
    minorLabel,
    majorLabel,
    yDomain,
    hoverWindowMs,
    showDateAxis,
    winCount,
    lossCount,
    pendingCount,
  } = React.useMemo(() => {
    const linesMinor: number[] = [];
    const linesMajor: number[] = [];
    let yMin = Number.POSITIVE_INFINITY;
    let yMax = Number.NEGATIVE_INFINITY;
    let stepMs = 60_000;
    let spanMs = 0;
    if (klines.length > 0) {
      const t0 = klines[0].t;
      const t1 = klines[klines.length - 1].t;
      spanMs = t1 - t0;
      if (klines.length >= 2) {
        stepMs = Math.max(60_000, klines[1].t - klines[0].t);
      }
      if (spanMs <= 7 * 3_600_000) {
        // <= 6h: 5m minor + 15m major
        const step = 5 * 60_000;
        for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
          if (t % (15 * 60_000) === 0) linesMajor.push(t);
          else linesMinor.push(t);
        }
      } else if (spanMs <= 26 * 3_600_000) {
        // ~24h: 15m minor + 1h major
        const step = 15 * 60_000;
        for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
          if (t % 3_600_000 === 0) linesMajor.push(t);
          else linesMinor.push(t);
        }
      } else {
        // ~3d: 1h minor + 4h major
        const step = 3_600_000;
        for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
          if (t % (4 * 3_600_000) === 0) linesMajor.push(t);
          else linesMinor.push(t);
        }
      }
      for (const k of klines) {
        if (k.l < yMin) yMin = k.l;
        if (k.h > yMax) yMax = k.h;
      }
    }
    const minorLabel =
      spanMs <= 7 * 3_600_000
        ? "5m 窗口界线"
        : spanMs <= 26 * 3_600_000
          ? "15m 窗口界线"
          : "1h 界线";
    const majorLabel =
      spanMs <= 7 * 3_600_000
        ? "15m 窗口界线"
        : spanMs <= 26 * 3_600_000
          ? "1h 界线"
          : "4h 界线";
    const span = yMax > yMin ? yMax - yMin : 1;
    const yDomain: [number, number] = [
      Math.floor(yMin - span * 0.08),
      Math.ceil(yMax + span * 0.08),
    ];
    // Order dots sit on the x-axis (bottom of plot); the dashed stem drawn
    // by the overlay connects the axis dot up to the order-time spot price.
    const axisValue = yDomain[0] + (yDomain[1] - yDomain[0]) * 0.015;
    const points: ChartActionDatum[] = actions.map((a) => ({
      ...a,
      t: a.ts,
      c: axisValue,
    }));
    const hoverWindowMs = Math.max(120_000, stepMs * 1.5);
    const showDateAxis = spanMs > 26 * 3_600_000;
    let winCount = 0;
    let lossCount = 0;
    let pendingCount = 0;
    for (const a of actions) {
      const r = predictionResult(a);
      if (r === "win") winCount += 1;
      else if (r === "loss") lossCount += 1;
      else pendingCount += 1;
    }
    return {
      points,
      linesMinor,
      linesMajor,
      minorLabel,
      majorLabel,
      yDomain,
      hoverWindowMs,
      showDateAxis,
      winCount,
      lossCount,
      pendingCount,
    };
  }, [actions, klines]);

  const handleMouseMove = React.useCallback(
    (state: {
      activeLabel?: unknown;
      activeCoordinate?: { x: number; y: number };
    }) => {
      const t = Number(state?.activeLabel);
      const coord = state?.activeCoordinate;
      if (!Number.isFinite(t) || !coord) {
        setHovered(null);
        return;
      }
      const nearest = nearestAction(actions, t);
      if (!nearest || Math.abs(nearest.ts - t) > hoverWindowMs) {
        setHovered(null);
        return;
      }
      setHovered({ action: nearest, x: coord.x, y: coord.y });
    },
    [actions, hoverWindowMs]
  );

  const handleMouseLeave = React.useCallback(() => setHovered(null), []);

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
  const wrapWidth = wrapRef.current?.clientWidth ?? 0;
  const tipLeft = hovered
    ? Math.max(124, Math.min(hovered.x, Math.max(124, wrapWidth - 124)))
    : 0;

  return (
    <div>
      <div
        ref={wrapRef}
        className="relative"
        style={{ width: "100%", height }}
        onMouseLeave={handleMouseLeave}
      >
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart
            data={klines}
            margin={{ top: 10, right: 14, left: 0, bottom: 0 }}
            onMouseMove={handleMouseMove}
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
              tickFormatter={(v: number) => formatBjTime(v, showDateAxis)}
              tick={{
                fill: palette.axis,
                fontSize: 10,
                fontFamily: "var(--font-jetbrains-mono), monospace",
              }}
            />
            <YAxis
              dataKey="c"
              type="number"
              domain={yDomain}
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
            {linesMinor.map((t) => (
              <ReferenceLine
                key={`wmin-${t}`}
                x={t}
                stroke={palette.axis}
                strokeOpacity={0.22}
                strokeDasharray="2 4"
              />
            ))}
            {linesMajor.map((t) => (
              <ReferenceLine
                key={`wmaj-${t}`}
                x={t}
                stroke={palette.axis}
                strokeOpacity={0.55}
                strokeDasharray="6 3"
              />
            ))}
            <Area
              type="monotone"
              dataKey="c"
              stroke={strokeColor}
              strokeWidth={1.75}
              fill={`url(#${gradientId})`}
              dot={false}
              activeDot={false}
              isAnimationActive={false}
            />
            {/* Recharts Scatter falls back to the chart-level (kline) data
                when its own data is empty, rendering one default-gray dot
                per candle. Never render it with zero actions. */}
            {points.length > 0 && (
              <Scatter data={points} isAnimationActive={false} shape={actionShape} />
            )}
            <Customized component={MetricsCapture} onOffset={handlePlotOffset} />
          </ComposedChart>
        </ResponsiveContainer>
        {plotOffset && (
          <svg
            className="pointer-events-none absolute inset-0 h-full w-full"
            aria-hidden="true"
          >
            {actions.map((a) => {
              const t0 = klines[0].t;
              const t1 = klines[klines.length - 1].t;
              if (t1 <= t0) return null;
              const x = plotOffset.left + ((a.ts - t0) / (t1 - t0)) * plotOffset.width;
              const yPrice =
                plotOffset.top +
                (1 - (a.price - yDomain[0]) / (yDomain[1] - yDomain[0])) *
                  plotOffset.height;
              const yAxis = plotOffset.top + plotOffset.height;
              const res = predictionResult(a);
              const topColor =
                res === "win" ? "#22c55e" : res === "loss" ? "#f43f5e" : a.color;
              return (
                <g key={`${a.strategyId}-${a.ts}`}>
                  <line
                    x1={x}
                    y1={yPrice}
                    x2={x}
                    y2={yAxis}
                    stroke={a.color}
                    strokeOpacity={res === "loss" ? 0.35 : 0.55}
                    strokeWidth={1}
                    strokeDasharray="3 3"
                  />
                  <circle
                    cx={x}
                    cy={yPrice}
                    r={res === "pending" ? 2.4 : 3}
                    fill={res === "pending" ? "var(--card)" : topColor}
                    stroke={res === "pending" ? a.color : "var(--card)"}
                    strokeWidth={res === "pending" ? 1.4 : 1}
                  />
                </g>
              );
            })}
          </svg>
        )}
        {hovered && (
          <div
            className="pointer-events-none absolute z-10"
            style={{
              left: tipLeft,
              top: Math.max(0, hovered.y - 12),
              transform: "translate(-50%, -100%)",
            }}
          >
            <ActionTooltip action={hovered.action} />
          </div>
        )}
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-muted-foreground">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-full border-2 border-emerald-500 bg-emerald-500/20" />
          买对 ({winCount})
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-flex h-2.5 w-2.5 items-center justify-center rounded-full border-2 border-rose-500 bg-rose-500/20 text-[8px] font-bold leading-none text-rose-500">
            ×
          </span>
          买错 ({lossCount})
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-full border-2 border-muted-foreground/70" />
          未结算 ({pendingCount})
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-0 w-4 border-t border-dashed border-muted-foreground/50" />
          {minorLabel}
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block h-0 w-4 border-t-2 border-dashed border-muted-foreground/70" />
          {majorLabel}
        </span>
        <span className="ml-auto font-mono tabular-nums">
          {winCount + lossCount > 0
            ? `胜率 ${((winCount / (winCount + lossCount)) * 100).toFixed(1)}% · `
            : ""}
          {actions.length} 笔标注
        </span>
      </div>
    </div>
  );
}
