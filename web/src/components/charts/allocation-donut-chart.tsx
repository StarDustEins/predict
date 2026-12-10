"use client";

import * as React from "react";
import {
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import type { StrategySummary } from "@/lib/types";
import { formatUsd } from "@/lib/format";
import { useChartPalette } from "@/components/charts/chart-palette";

interface AllocationDonutChartProps {
  strategies: StrategySummary[];
  /** 钱包总权益（USDC）；未知时传 null，闲置资金切片将省略 */
  walletEquityUsdc: number | null;
  /** 闲置资金占比（%） */
  idleCashPct: number;
  height?: number;
}

interface Slice {
  id: string;
  name: string;
  value: number;
}

interface TooltipPayloadEntry {
  name?: string;
  value?: number;
  payload?: Slice;
}

function DonutTooltip({
  active,
  payload,
  total,
}: {
  active?: boolean;
  payload?: TooltipPayloadEntry[];
  total: number;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const slice = payload[0].payload;
  if (!slice) return null;
  const share = total > 0 ? ((slice.value / total) * 100).toFixed(1) : "0.0";

  return (
    <div className="rounded-xl border border-border bg-popover/95 px-3 py-2 text-xs shadow-xl backdrop-blur-md">
      <div className="flex items-center justify-between gap-5 font-mono text-[11px] tabular-nums">
        <span className="text-muted-foreground">{slice.name}</span>
        <span className="font-semibold text-foreground">
          {formatUsd(slice.value, { decimals: 0 })}
        </span>
      </div>
      <div className="mt-0.5 text-right font-mono text-[10px] text-muted-foreground">
        占比 {share}%
      </div>
    </div>
  );
}

/** 资金分配环形图：各策略资金池 + 闲置 USDC 储备，类别色板区分。 */
export function AllocationDonutChart({
  strategies,
  walletEquityUsdc,
  idleCashPct,
  height = 260,
}: AllocationDonutChartProps) {
  const palette = useChartPalette();

  const { slices, total } = React.useMemo(() => {
    const poolSlices: Slice[] = strategies
      .filter((s) => s.pool_usdc > 0.005)
      .map((s) => ({
        id: s.strategy_id,
        name: s.label || s.strategy_id,
        value: s.pool_usdc,
      }));

    const hasEquity = walletEquityUsdc !== null && walletEquityUsdc > 0;
    const idleUsdc = hasEquity
      ? Math.max(0, (walletEquityUsdc * idleCashPct) / 100)
      : 0;
    if (idleUsdc > 0.005) {
      poolSlices.push({ id: "__idle__", name: "闲置资金", value: idleUsdc });
    }

    const sum = poolSlices.reduce((acc, s) => acc + s.value, 0);
    return { slices: poolSlices, total: sum };
  }, [strategies, walletEquityUsdc, idleCashPct]);

  if (slices.length === 0) {
    return (
      <div
        style={{ height }}
        className="flex items-center justify-center rounded-lg border border-dashed border-border/80 bg-muted/20 font-mono text-xs text-muted-foreground"
      >
        暂无资金分配数据
      </div>
    );
  }

  return (
    <div style={{ width: "100%", height }}>
      <ResponsiveContainer width="100%" height="100%">
        <PieChart>
          <Tooltip content={<DonutTooltip total={total} />} />
          <Pie
            data={slices}
            dataKey="value"
            nameKey="name"
            innerRadius="58%"
            outerRadius="88%"
            paddingAngle={slices.length > 1 ? 2 : 0}
            strokeWidth={0}
            isAnimationActive={false}
          >
            {slices.map((slice, i) => (
              <Cell
                key={slice.id}
                fill={
                  slice.id === "__idle__"
                    ? palette.neutral
                    : palette.categories[i % palette.categories.length]
                }
                fillOpacity={slice.id === "__idle__" ? 0.45 : 0.9}
              />
            ))}
          </Pie>
          <Legend
            iconType="circle"
            iconSize={7}
            layout="vertical"
            align="right"
            verticalAlign="middle"
            formatter={(value: string) => (
              <span
                style={{
                  color: "var(--foreground)",
                  fontSize: 11,
                  fontFamily: "var(--font-jetbrains-mono), monospace",
                }}
              >
                {value}
              </span>
            )}
          />
        </PieChart>
      </ResponsiveContainer>
    </div>
  );
}
