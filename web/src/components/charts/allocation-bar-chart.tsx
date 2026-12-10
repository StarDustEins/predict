"use client";

import * as React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { RiskDecision } from "@/lib/types";
import { formatPct } from "@/lib/format";
import { useChartPalette } from "@/components/charts/chart-palette";

interface AllocationRow {
  name: string;
  base: number;
  dynamic: number;
}

interface AllocationBarChartProps {
  decisions: RiskDecision[];
  idleCashPct: number;
}

function AllocationTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean;
  payload?: Array<{ name: string; value: number; color: string }>;
  label?: string;
}) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="rounded-xl border border-border bg-popover/95 px-3 py-2 text-xs shadow-xl backdrop-blur-md">
      <div className="mb-1 font-medium text-foreground">{label}</div>
      <div className="space-y-1 font-mono text-[11px] tabular-nums">
        {payload.map((entry) => (
          <div key={entry.name} className="flex items-center justify-between gap-4">
            <span className="inline-flex items-center gap-1.5 text-muted-foreground">
              <span
                className="h-2 w-2 rounded-xs"
                style={{ backgroundColor: entry.color }}
              />
              {entry.name}
            </span>
            <span className="font-semibold text-foreground">
              {formatPct(entry.value)}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function AllocationBarChart({
  decisions,
  idleCashPct,
}: AllocationBarChartProps) {
  const palette = useChartPalette();

  const rows = React.useMemo<AllocationRow[]>(() => {
    const live = decisions.filter(
      (d) =>
        d.mode.toUpperCase() === "LIVE" ||
        d.base_weight_pct > 0 ||
        d.dynamic_weight_pct > 0
    );
    const totalBase = live.reduce((acc, d) => acc + d.base_weight_pct, 0);
    const baseIdle = Math.max(0, Number((100 - totalBase).toFixed(1)));

    return [
      ...live.map((d) => ({
        name: d.label || d.strategy_id,
        base: d.base_weight_pct,
        dynamic: d.dynamic_weight_pct,
      })),
      {
        name: "闲置资金",
        base: baseIdle,
        dynamic: idleCashPct,
      },
    ];
  }, [decisions, idleCashPct]);

  const height = Math.max(220, rows.length * 38);

  return (
    <div style={{ width: "100%", height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={rows}
          layout="vertical"
          margin={{ top: 6, right: 20, left: 10, bottom: 4 }}
          barGap={3}
        >
          <CartesianGrid
            strokeDasharray="3 3"
            horizontal={false}
            stroke={palette.grid}
          />
          <XAxis
            type="number"
            domain={[0, "auto"]}
            tickLine={false}
            axisLine={false}
            tickFormatter={(v: number) => `${v}%`}
            tick={{
              fill: palette.axis,
              fontSize: 10,
              fontFamily: "var(--font-jetbrains-mono), monospace",
            }}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={132}
            tickLine={false}
            axisLine={false}
            tick={{ fill: palette.axis, fontSize: 11 }}
          />
          <Tooltip
            content={<AllocationTooltip />}
            cursor={{ fill: palette.cursorFill }}
          />
          <Legend
            wrapperStyle={{
              fontSize: 11,
              fontFamily: "var(--font-jetbrains-mono), monospace",
            }}
          />
          <Bar
            dataKey="base"
            name="基础权重 %"
            fill={palette.neutral}
            fillOpacity={0.55}
            radius={[0, 4, 4, 0]}
            barSize={10}
            isAnimationActive={false}
          />
          <Bar
            dataKey="dynamic"
            name="动态权重 %"
            fill={palette.cyan}
            radius={[0, 4, 4, 0]}
            barSize={10}
            isAnimationActive={false}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
