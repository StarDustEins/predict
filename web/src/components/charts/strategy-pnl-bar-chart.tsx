"use client";

import * as React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { StrategySummary } from "@/lib/types";
import { formatInt, formatPct, formatUsd } from "@/lib/format";
import { pnlHex, useChartPalette } from "@/components/charts/chart-palette";

interface StrategyPnlBarChartProps {
  strategies: StrategySummary[];
  height?: number;
  /** 最多展示的策略条数（按净盈亏绝对值排序截取） */
  maxItems?: number;
}

interface PnlRow {
  id: string;
  name: string;
  net_pnl: number;
  roi_pct: number;
  record: string;
  mode: string;
}

interface TooltipPayloadEntry {
  payload?: PnlRow;
}

function PnlTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: TooltipPayloadEntry[];
}) {
  if (!active || !payload || payload.length === 0) return null;
  const row = payload[0].payload;
  if (!row) return null;

  return (
    <div className="rounded-xl border border-border bg-popover/95 px-3 py-2 text-xs shadow-xl backdrop-blur-md">
      <div className="mb-1 font-medium text-foreground">{row.name}</div>
      <div className="space-y-0.5 font-mono text-[11px] tabular-nums">
        <div className="flex items-center justify-between gap-5">
          <span className="text-muted-foreground">净盈亏</span>
          <span className="font-semibold text-foreground">
            {formatUsd(row.net_pnl, { signed: true })}
          </span>
        </div>
        <div className="flex items-center justify-between gap-5">
          <span className="text-muted-foreground">ROI</span>
          <span className="text-foreground">
            {formatPct(row.roi_pct, { signed: true })}
          </span>
        </div>
        <div className="flex items-center justify-between gap-5">
          <span className="text-muted-foreground">战绩</span>
          <span className="text-foreground">{row.record}</span>
        </div>
      </div>
    </div>
  );
}

/**
 * 策略盈亏对比条形图：横条按净盈亏排序，盈绿亏红直接标注，
 * 弱化轴线、无图例（颜色即语义）。
 */
export function StrategyPnlBarChart({
  strategies,
  height,
  maxItems = 12,
}: StrategyPnlBarChartProps) {
  const palette = useChartPalette();

  const rows = React.useMemo<PnlRow[]>(() => {
    return [...strategies]
      .sort((a, b) => b.net_pnl - a.net_pnl)
      .slice(0, maxItems)
      .map((s) => ({
        id: s.strategy_id,
        name: s.label || s.strategy_id,
        net_pnl: s.net_pnl,
        roi_pct: s.roi_pct,
        record: `${formatInt(s.wins)}胜 / ${formatInt(s.losses)}负`,
        mode: s.mode,
      }));
  }, [strategies, maxItems]);

  if (rows.length === 0) {
    return (
      <div
        style={{ height: height ?? 240 }}
        className="flex items-center justify-center rounded-lg border border-dashed border-border/80 bg-muted/20 font-mono text-xs text-muted-foreground"
      >
        当前筛选下没有策略盈亏数据
      </div>
    );
  }

  const resolvedHeight = height ?? Math.max(220, rows.length * 34);

  return (
    <div style={{ width: "100%", height: resolvedHeight }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={rows}
          layout="vertical"
          margin={{ top: 4, right: 44, left: 8, bottom: 4 }}
          barCategoryGap="24%"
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
            tickFormatter={(v: number) => formatUsd(v, { compact: true })}
            tick={{
              fill: palette.axis,
              fontSize: 10,
              fontFamily: "var(--font-jetbrains-mono), monospace",
            }}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={118}
            tickLine={false}
            axisLine={false}
            tick={{ fill: palette.axis, fontSize: 11 }}
          />
          <Tooltip
            content={<PnlTooltip />}
            cursor={{ fill: palette.cursorFill }}
          />
          <Bar dataKey="net_pnl" name="净盈亏" barSize={14} isAnimationActive={false}>
            {rows.map((row) => (
              <Cell key={row.id} fill={pnlHex(row.net_pnl, palette)} fillOpacity={0.85} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
