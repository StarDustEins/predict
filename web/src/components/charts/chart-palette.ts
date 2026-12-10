"use client";

import { useTheme } from "next-themes";

/**
 * Theme-aware dataviz palette. Recharts renders SVG, so Tailwind classes do
 * not reach axis ticks / series fills; colours are passed as literal strings.
 * Values mirror the `--chart-*` design tokens in globals.css — keep in sync.
 */
export interface ChartPalette {
  /** 盈利 / 上涨 */
  up: string;
  /** 亏损 / 下跌 */
  down: string;
  /** 主强调色（青） */
  cyan: string;
  /** 中性序列色（灰） */
  neutral: string;
  /** 类别色板（≥6 色，明暗主题均可读） */
  categories: string[];
  grid: string;
  axis: string;
  /** tooltip 十字线 / hover 底色 */
  cursorFill: string;
}

const LIGHT: ChartPalette = {
  up: "#059669",
  down: "#e11d48",
  cyan: "#0891b2",
  neutral: "#94a3b8",
  categories: ["#0891b2", "#7c3aed", "#d97706", "#db2777", "#0284c7", "#65a30d"],
  grid: "rgba(15, 23, 42, 0.08)",
  axis: "#64748b",
  cursorFill: "rgba(15, 23, 42, 0.05)",
};

const DARK: ChartPalette = {
  up: "#34d399",
  down: "#fb7185",
  cyan: "#22d3ee",
  neutral: "#64748b",
  categories: ["#22d3ee", "#a78bfa", "#fbbf24", "#f472b6", "#38bdf8", "#a3e635"],
  grid: "rgba(148, 163, 184, 0.1)",
  axis: "#64748b",
  cursorFill: "rgba(148, 163, 184, 0.08)",
};

/** SSR / 首帧未解析主题时回落到暗色（与 defaultTheme="dark" 一致）。 */
export function useChartPalette(): ChartPalette {
  const { resolvedTheme } = useTheme();
  return resolvedTheme === "light" ? LIGHT : DARK;
}

/** 多空语义色：盈绿亏红，两套主题对比度均足够。 */
export function pnlHex(value: number, palette: ChartPalette): string {
  if (value > 0.0001) return palette.up;
  if (value < -0.0001) return palette.down;
  return palette.neutral;
}
