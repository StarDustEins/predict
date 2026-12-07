"use client";

import * as React from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { EquityPoint } from "@/lib/types";
import { formatUsd, pnlColorClass } from "@/lib/format";

interface EquityCurveChartProps {
  data: EquityPoint[];
  height?: number;
  compact?: boolean;
  accent?: "cyan" | "emerald" | "rose";
}

interface TooltipPayloadItem {
  payload: EquityPoint;
}

function CustomEquityTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: TooltipPayloadItem[];
}) {
  if (!active || !payload || payload.length === 0) return null;
  const pt = payload[0].payload;

  return (
    <div className="rounded-xl border border-border bg-popover/95 px-3 py-2.5 text-xs shadow-xl backdrop-blur-md">
      <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
        {pt.ts_bj || pt.label} BJ
      </div>
      <div className="space-y-1 font-mono tabular-nums">
        <div className="flex items-center justify-between gap-5">
          <span className="text-muted-foreground">Cumulative</span>
          <span className={`font-semibold ${pnlColorClass(pt.cumulative_pnl)}`}>
            {formatUsd(pt.cumulative_pnl, { signed: true })}
          </span>
        </div>
        <div className="flex items-center justify-between gap-5">
          <span className="text-muted-foreground">Window PnL</span>
          <span className={pnlColorClass(pt.window_pnl)}>
            {formatUsd(pt.window_pnl, { signed: true })}
          </span>
        </div>
        <div className="flex items-center justify-between gap-5">
          <span className="text-muted-foreground">Drawdown</span>
          <span className={pt.drawdown < 0 ? "text-rose-500 dark:text-rose-400" : "text-muted-foreground"}>
            {formatUsd(pt.drawdown)}
          </span>
        </div>
      </div>
    </div>
  );
}

export function EquityCurveChart({
  data,
  height = 280,
  compact = false,
  accent,
}: EquityCurveChartProps) {
  const gradientId = React.useId().replace(/:/g, "");

  const latest = data.length > 0 ? data[data.length - 1].cumulative_pnl : 0;
  const resolvedAccent =
    accent ?? (latest < 0 ? "rose" : latest > 0 ? "emerald" : "cyan");

  const strokeColor =
    resolvedAccent === "emerald"
      ? "#10b981"
      : resolvedAccent === "rose"
        ? "#f43f5e"
        : "#22d3ee";

  if (!data || data.length === 0) {
    return (
      <div
        style={{ height }}
        className="flex items-center justify-center rounded-lg border border-dashed border-border/80 bg-muted/20 text-xs text-muted-foreground font-mono"
      >
        No settled equity observations yet
      </div>
    );
  }

  return (
    <div style={{ width: "100%", height }}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart
          data={data}
          margin={
            compact
              ? { top: 8, right: 8, left: -12, bottom: 0 }
              : { top: 10, right: 14, left: 0, bottom: 0 }
          }
        >
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={strokeColor} stopOpacity={0.26} />
              <stop offset="85%" stopColor={strokeColor} stopOpacity={0.02} />
              <stop offset="100%" stopColor={strokeColor} stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid
            strokeDasharray="3 3"
            vertical={false}
            stroke="var(--chart-grid)"
          />
          <XAxis
            dataKey="label"
            tickLine={false}
            axisLine={false}
            minTickGap={compact ? 36 : 28}
            tick={{
              fill: "var(--chart-axis)",
              fontSize: 10,
              fontFamily: "var(--font-jetbrains-mono), monospace",
            }}
          />
          <YAxis
            tickLine={false}
            axisLine={false}
            width={compact ? 52 : 62}
            tickFormatter={(v: number) => formatUsd(v, { compact: true })}
            tick={{
              fill: "var(--chart-axis)",
              fontSize: 10,
              fontFamily: "var(--font-jetbrains-mono), monospace",
            }}
          />
          <ReferenceLine
            y={0}
            stroke="var(--chart-axis)"
            strokeOpacity={0.35}
            strokeDasharray="2 2"
          />
          <Tooltip content={<CustomEquityTooltip />} />
          <Area
            type="monotone"
            dataKey="cumulative_pnl"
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
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
