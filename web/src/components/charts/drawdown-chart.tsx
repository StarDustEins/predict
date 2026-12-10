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
import { formatUsd } from "@/lib/format";
import { useChartPalette } from "@/components/charts/chart-palette";

interface DrawdownChartProps {
  data: EquityPoint[];
  height?: number;
}

interface TooltipPayloadItem {
  payload: EquityPoint;
}

function DrawdownTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: TooltipPayloadItem[];
}) {
  if (!active || !payload || payload.length === 0) return null;
  const pt = payload[0].payload;

  return (
    <div className="rounded-xl border border-border bg-popover/95 px-3 py-2 text-xs shadow-xl backdrop-blur-md">
      <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
        {pt.ts_bj || pt.label}（北京）
      </div>
      <div className="flex items-center justify-between gap-5 font-mono tabular-nums">
        <span className="text-muted-foreground">回撤深度</span>
        <span className="font-semibold text-rose-500 dark:text-rose-400">
          {formatUsd(pt.drawdown)}
        </span>
      </div>
    </div>
  );
}

/** 回撤曲线：取自权益序列的逐点回撤字段，亏损区间红色填充。 */
export function DrawdownChart({ data, height = 220 }: DrawdownChartProps) {
  const palette = useChartPalette();
  const gradientId = React.useId().replace(/:/g, "");

  if (!data || data.length === 0) {
    return (
      <div
        style={{ height }}
        className="flex items-center justify-center rounded-lg border border-dashed border-border/80 bg-muted/20 font-mono text-xs text-muted-foreground"
      >
        暂无回撤数据
      </div>
    );
  }

  return (
    <div style={{ width: "100%", height }}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart
          data={data}
          margin={{ top: 8, right: 12, left: 0, bottom: 0 }}
        >
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={palette.down} stopOpacity={0.05} />
              <stop offset="100%" stopColor={palette.down} stopOpacity={0.3} />
            </linearGradient>
          </defs>
          <CartesianGrid
            strokeDasharray="3 3"
            vertical={false}
            stroke={palette.grid}
          />
          <XAxis
            dataKey="label"
            tickLine={false}
            axisLine={false}
            minTickGap={30}
            tick={{
              fill: palette.axis,
              fontSize: 10,
              fontFamily: "var(--font-jetbrains-mono), monospace",
            }}
          />
          <YAxis
            tickLine={false}
            axisLine={false}
            width={56}
            tickFormatter={(v: number) => formatUsd(v, { compact: true })}
            tick={{
              fill: palette.axis,
              fontSize: 10,
              fontFamily: "var(--font-jetbrains-mono), monospace",
            }}
          />
          <ReferenceLine
            y={0}
            stroke={palette.axis}
            strokeOpacity={0.35}
            strokeDasharray="2 2"
          />
          <Tooltip
            content={<DrawdownTooltip />}
            cursor={{ stroke: palette.axis, strokeOpacity: 0.3 }}
          />
          <Area
            type="monotone"
            dataKey="drawdown"
            name="回撤"
            stroke={palette.down}
            strokeWidth={1.5}
            fill={`url(#${gradientId})`}
            dot={false}
            activeDot={{
              r: 3,
              strokeWidth: 1.5,
              stroke: palette.down,
              fill: "var(--card)",
            }}
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
