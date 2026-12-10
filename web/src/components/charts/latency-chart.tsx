"use client";

import * as React from "react";
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { LatencyEndpoint } from "@/lib/types";
import { formatLatencyMs, formatPct } from "@/lib/format";
import { useChartPalette } from "@/components/charts/chart-palette";

interface LatencyChartProps {
  endpoints: LatencyEndpoint[];
  height?: number;
}

interface LatencyRow {
  name: string;
  p50: number | null;
  p95: number | null;
  ok_rate: number | null;
}

interface TooltipPayloadItem {
  dataKey?: string | number;
  payload?: LatencyRow;
}

function LatencyTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: TooltipPayloadItem[];
}) {
  if (!active || !payload || payload.length === 0) return null;
  const row = payload[0].payload;
  if (!row) return null;

  return (
    <div className="rounded-xl border border-border bg-popover/95 px-3 py-2 text-xs shadow-xl backdrop-blur-md">
      <div className="mb-1 font-medium text-foreground">{row.name}</div>
      <div className="space-y-0.5 font-mono text-[11px] tabular-nums">
        <div className="flex items-center justify-between gap-6">
          <span className="text-muted-foreground">P50 延迟</span>
          <span className="text-foreground">{formatLatencyMs(row.p50)}</span>
        </div>
        <div className="flex items-center justify-between gap-6">
          <span className="text-muted-foreground">P95 延迟</span>
          <span className="text-foreground">{formatLatencyMs(row.p95)}</span>
        </div>
        <div className="flex items-center justify-between gap-6">
          <span className="text-muted-foreground">成功率</span>
          <span className="text-foreground">
            {row.ok_rate !== null ? formatPct(row.ok_rate) : "—"}
          </span>
        </div>
      </div>
    </div>
  );
}

/**
 * 端点延迟可视化：P50 / P95 横向条形 + 成功率折线（右轴）。
 * 少网格线、轴线弱化、tooltip 直接标注。
 */
export function LatencyChart({ endpoints, height }: LatencyChartProps) {
  const palette = useChartPalette();

  const rows = React.useMemo<LatencyRow[]>(
    () =>
      endpoints.map((ep) => ({
        name: ep.name,
        p50: ep.p50_ms,
        p95: ep.p95_ms,
        ok_rate: ep.ok_rate_pct ?? null,
      })),
    [endpoints]
  );

  if (rows.length === 0) {
    return (
      <div
        style={{ height: height ?? 220 }}
        className="flex items-center justify-center rounded-lg border border-dashed border-border/80 bg-muted/20 font-mono text-xs text-muted-foreground"
      >
        暂无延迟探测数据
      </div>
    );
  }

  const resolvedHeight = height ?? Math.max(220, rows.length * 46);

  return (
    <div style={{ width: "100%", height: resolvedHeight }}>
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart
          data={rows}
          layout="vertical"
          margin={{ top: 6, right: 12, left: 8, bottom: 4 }}
          barGap={4}
        >
          <CartesianGrid
            strokeDasharray="3 3"
            horizontal={false}
            stroke={palette.grid}
          />
          <XAxis
            type="number"
            tickLine={false}
            axisLine={false}
            tickFormatter={(v: number) => `${v}ms`}
            tick={{
              fill: palette.axis,
              fontSize: 10,
              fontFamily: "var(--font-jetbrains-mono), monospace",
            }}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={112}
            tickLine={false}
            axisLine={false}
            tick={{ fill: palette.axis, fontSize: 11 }}
          />
          <YAxis
            yAxisId="rate"
            type="number"
            orientation="right"
            domain={[0, 100]}
            tickLine={false}
            axisLine={false}
            tickFormatter={(v: number) => `${v}%`}
            tick={{
              fill: palette.axis,
              fontSize: 10,
              fontFamily: "var(--font-jetbrains-mono), monospace",
            }}
          />
          <Tooltip
            content={<LatencyTooltip />}
            cursor={{ fill: palette.cursorFill }}
          />
          <Legend
            wrapperStyle={{
              fontSize: 11,
              fontFamily: "var(--font-jetbrains-mono), monospace",
            }}
          />
          <Bar
            dataKey="p50"
            name="P50 延迟 (ms)"
            fill={palette.cyan}
            fillOpacity={0.85}
            radius={[0, 4, 4, 0]}
            barSize={10}
            isAnimationActive={false}
          />
          <Bar
            dataKey="p95"
            name="P95 延迟 (ms)"
            fill={palette.categories[2]}
            fillOpacity={0.85}
            radius={[0, 4, 4, 0]}
            barSize={10}
            isAnimationActive={false}
          />
          <Line
            yAxisId="rate"
            dataKey="ok_rate"
            name="成功率 (%)"
            stroke={palette.up}
            strokeWidth={1.75}
            dot={{ r: 2.5, fill: palette.up }}
            isAnimationActive={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
