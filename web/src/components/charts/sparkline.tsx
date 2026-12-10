"use client";

import * as React from "react";
import { Area, AreaChart, ResponsiveContainer } from "recharts";
import { useChartPalette } from "@/components/charts/chart-palette";

interface SparklineProps {
  data: number[];
  height?: number;
  /** 显式指定颜色；缺省按末值多空语义着色 */
  color?: string;
}

/** 迷你趋势 sparkline：无坐标轴，直接嵌入统计卡片。 */
export function Sparkline({ data, height = 30, color }: SparklineProps) {
  const palette = useChartPalette();
  const gradientId = React.useId().replace(/:/g, "");

  if (!data || data.length < 2) {
    return <div style={{ height }} />;
  }

  const resolved = color ?? (data[data.length - 1] >= data[0] ? palette.up : palette.down);
  const points = data.map((value, i) => ({ i, value }));

  return (
    <div style={{ width: "100%", height }} className="opacity-90">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={points} margin={{ top: 2, right: 0, left: 0, bottom: 0 }}>
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={resolved} stopOpacity={0.24} />
              <stop offset="100%" stopColor={resolved} stopOpacity={0} />
            </linearGradient>
          </defs>
          <Area
            type="monotone"
            dataKey="value"
            stroke={resolved}
            strokeWidth={1.5}
            fill={`url(#${gradientId})`}
            dot={false}
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
