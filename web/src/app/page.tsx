"use client";

import * as React from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowUpRight,
  Check,
  Layers,
  PiggyBank,
  RotateCcw,
  Target,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import {
  fetchBtcKlines,
  fetchOverview,
  fetchStrategies,
  fetchTrades,
} from "@/lib/api";
import type {
  EquityPoint,
  FillRecord,
  KlinePoint,
  ModeFilter,
  OverviewResponse,
  StrategySummary,
  WindowRecord,
} from "@/lib/types";
import {
  formatInt,
  formatPct,
  formatPrice,
  formatShares,
  formatShortId,
  formatUsd,
  pnlColorClass,
} from "@/lib/format";
import { useTerminal } from "@/components/providers";
import { EquityCurveChart } from "@/components/charts/equity-curve-chart";
import {
  BtcPriceChart,
  type BtcActionPoint,
} from "@/components/charts/btc-price-chart";
import { useChartPalette } from "@/components/charts/chart-palette";
import { DrawdownChart } from "@/components/charts/drawdown-chart";
import { StrategyPnlBarChart } from "@/components/charts/strategy-pnl-bar-chart";
import { AllocationDonutChart } from "@/components/charts/allocation-donut-chart";
import { StatTile } from "@/components/charts/stat-tile";
import {
  ParticipationText,
  StrategyBoard,
} from "@/components/strategies/strategy-board";
import {
  FeedBadge,
  ModeBadge,
  OutcomeBadge,
  RiskTierBadge,
} from "@/components/shared/telemetry-badges";
import { CollapsibleCard } from "@/components/shared/collapsible-card";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";

/** ts_bj 兼容 "2026-12-07 08:00:00"（实时）与 "12-07 08:00"（预览）两种格式。 */
function dayKeyOf(tsBj: string | undefined): string {
  if (!tsBj) return "";
  const m = tsBj.match(/^(?:\d{4}-)?(\d{2}-\d{2})/);
  return m ? m[1] : "";
}

type ChartRangeKey = "1h" | "6h" | "24h" | "3d";

const CHART_PRESETS: Record<
  ChartRangeKey,
  { interval: string; limit: number; candleMs: number; tradesLimit: number }
> = {
  "1h": { interval: "1m", limit: 60, candleMs: 60_000, tradesLimit: 500 },
  "6h": { interval: "1m", limit: 360, candleMs: 60_000, tradesLimit: 1000 },
  "24h": { interval: "5m", limit: 288, candleMs: 300_000, tradesLimit: 2500 },
  "3d": { interval: "15m", limit: 288, candleMs: 900_000, tradesLimit: 5000 },
};

/** 取不晚于 ts 的最后一根 K 线收盘价（成交点纵轴回退值）。 */
function closeAtOrBefore(klines: KlinePoint[], ts: number): number | null {
  let lo = 0;
  let hi = klines.length - 1;
  let best: number | null = null;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (klines[mid].t <= ts) {
      best = klines[mid].c;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return best;
}

/** 将权益序列按北京日期分桶（key 为 "MM-DD"）。 */
function groupByBjDay(curve: EquityPoint[]): Map<string, EquityPoint[]> {
  const buckets = new Map<string, EquityPoint[]>();
  for (const pt of curve) {
    const key = dayKeyOf(pt.ts_bj);
    if (!key) continue;
    const bucket = buckets.get(key);
    if (bucket) bucket.push(pt);
    else buckets.set(key, [pt]);
  }
  return buckets;
}

export default function OverviewPage() {
  const router = useRouter();
  const {
    refreshTick,
    setDataSource,
    setServiceName,
    setIsRefreshing,
    markUpdated,
  } = useTerminal();

  // 默认展示实盘统计：纸盘盈亏不得混入实盘口径，「全部」需用户显式切换。
  const [mode, setMode] = React.useState<ModeFilter>("LIVE");
  const [data, setData] = React.useState<OverviewResponse | null>(null);
  const [loading, setLoading] = React.useState<boolean>(true);

  const [selectedStrategies, setSelectedStrategies] =
    React.useState<ReadonlySet<string>>(new Set());
  const selectedStrategyIds = React.useMemo(
    () => Array.from(selectedStrategies).sort(),
    [selectedStrategies]
  );

  React.useEffect(() => {
    let active = true;
    setIsRefreshing(true);

    fetchOverview(mode, selectedStrategyIds)
      .then((res) => {
        if (!active) return;
        setData(res);
        setDataSource(res.data_source);
        if (res.service_name) setServiceName(res.service_name);
        markUpdated();
      })
      .finally(() => {
        if (!active) return;
        setLoading(false);
        setIsRefreshing(false);
      });

    return () => {
      active = false;
    };
  }, [
    mode,
    selectedStrategyIds,
    refreshTick,
    setDataSource,
    setServiceName,
    setIsRefreshing,
    markUpdated,
  ]);

  // BTC 走势图：K 线 + 成交标注。图表数据独立于总览模式页签，始终含
  // 实盘 + 纸盘全部策略；筛选集为空 = 全部策略显示。
  const palette = useChartPalette();
  const [chartRangeKey, setChartRangeKey] = React.useState<ChartRangeKey>("6h");
  const [klines, setKlines] = React.useState<KlinePoint[]>([]);
  const [chartFills, setChartFills] = React.useState<FillRecord[]>([]);
  const [chartWindows, setChartWindows] = React.useState<WindowRecord[]>([]);
  const [chartStrategies, setChartStrategies] = React.useState<StrategySummary[]>(
    []
  );

  React.useEffect(() => {
    let active = true;
    const preset = CHART_PRESETS[chartRangeKey];
    fetchBtcKlines(preset.interval, preset.limit).then((res) => {
      if (active) setKlines(res.points);
    });
    fetchTrades({ tab: "fills", mode: "ALL", limit: preset.tradesLimit })
      .then((res) => {
        if (active) setChartFills(res.fills);
      })
      .catch(() => {
        if (active) setChartFills([]);
      });
    fetchTrades({ tab: "windows", mode: "ALL", limit: preset.tradesLimit })
      .then((res) => {
        if (active) setChartWindows(res.windows);
      })
      .catch(() => {
        if (active) setChartWindows([]);
      });
    fetchStrategies()
      .then((res) => {
        if (active) setChartStrategies(res.strategies);
      })
      .catch(() => {
        if (active) setChartStrategies([]);
      });
    return () => {
      active = false;
    };
  }, [refreshTick, chartRangeKey]);

  const chartStrategyList = React.useMemo(
    () =>
      chartStrategies.length > 0
        ? chartStrategies
        : (data?.strategies ?? []),
    [chartStrategies, data]
  );

  const strategyColorById = React.useMemo(() => {
    const map = new Map<string, string>();
    chartStrategyList.forEach((s, i) => {
      map.set(s.strategy_id, palette.categories[i % palette.categories.length]);
    });
    return map;
  }, [chartStrategyList, palette]);

  const chartRange = React.useMemo(() => {
    if (klines.length === 0) return null;
    const preset = CHART_PRESETS[chartRangeKey];
    return {
      t0: klines[0].t,
      t1: klines[klines.length - 1].t + preset.candleMs,
    };
  }, [klines, chartRangeKey]);

  // Aggregate to one annotation per (strategy, window): the first order.
  // Raw fill-level dots for every add/hedge overwhelm the chart. Fills whose
  // strategy is not in the chart roster (empty/test rows) are dropped — they
  // rendered as un-attributed gray dots.
  const aggregatedFills = React.useMemo(() => {
    if (!chartRange) return [] as FillRecord[];
    const knownStrategy =
      strategyColorById.size > 0
        ? (id: string) => strategyColorById.has(id)
        : () => true;
    const sorted = [...chartFills]
      .map((f) => ({ f, ts: f.ts_utc ? Date.parse(f.ts_utc) : Number.NaN }))
      .filter(
        (x) =>
          !Number.isNaN(x.ts) &&
          x.ts >= chartRange.t0 &&
          x.ts <= chartRange.t1 &&
          x.f.symbol.toUpperCase().startsWith("BTC") &&
          knownStrategy(x.f.strategy_id)
      )
      .sort((a, b) => a.ts - b.ts);
    const seen = new Set<string>();
    const out: FillRecord[] = [];
    for (const { f } of sorted) {
      const key = `${f.strategy_id}|${f.condition_id}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(f);
    }
    return out;
  }, [chartFills, chartRange, strategyColorById]);

  const fillsByStrategy = React.useMemo(() => {
    const counts = new Map<string, number>();
    for (const f of aggregatedFills) {
      counts.set(f.strategy_id, (counts.get(f.strategy_id) ?? 0) + 1);
    }
    return counts;
  }, [aggregatedFills]);

  const chartActions = React.useMemo<BtcActionPoint[]>(() => {
    if (!chartRange || klines.length === 0) return [];
    const labelById = new Map(
      chartStrategyList.map((s) => [s.strategy_id, s.label])
    );
    const resultByFillKey = new Map(
      chartWindows.map((w) => [`${w.strategy_id}|${w.condition_id}`, w])
    );
    const out: BtcActionPoint[] = [];
    for (const f of aggregatedFills) {
      if (
        selectedStrategies.size > 0 &&
        !selectedStrategies.has(f.strategy_id)
      ) {
        continue;
      }
      const ts = f.ts_utc ? Date.parse(f.ts_utc) : Number.NaN;
      if (Number.isNaN(ts)) continue;
      const price =
        f.spot_mid ?? closeAtOrBefore(klines, ts) ?? klines[klines.length - 1].c;
      const win = resultByFillKey.get(`${f.strategy_id}|${f.condition_id}`);
      out.push({
        ts,
        price,
        strategyId: f.strategy_id,
        strategyLabel:
          f.strategy_label || labelById.get(f.strategy_id) || f.strategy_id,
        outcome: f.outcome,
        intent: f.intent || "BUILD",
        liquidity: f.liquidity,
        fillPrice: f.price,
        shares: f.shares,
        color: strategyColorById.get(f.strategy_id) ?? palette.neutral,
        windowWinner: win?.winner || undefined,
        windowPnl: win ? win.net_pnl : null,
      });
    }
    out.sort((a, b) => a.ts - b.ts);
    return out;
  }, [
    aggregatedFills,
    chartRange,
    chartStrategyList,
    chartWindows,
    klines,
    palette,
    selectedStrategies,
    strategyColorById,
  ]);

  const toggleStrategyFilter = React.useCallback((id: string) => {
    setSelectedStrategies((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

  const kpis = data?.kpis;
  const curve = React.useMemo(
    () => data?.equity_curve ?? [],
    [data]
  );

  /** 最近一个北京交易日（曲线内）的盈亏汇总，作为「当日盈亏」。 */
  const dayStats = React.useMemo(() => {
    if (curve.length === 0) return null;
    const buckets = groupByBjDay(curve);
    const lastKey = dayKeyOf(curve[curve.length - 1].ts_bj);
    const pts = buckets.get(lastKey);
    if (!pts || pts.length === 0) return null;
    const pnl = pts.reduce((acc, p) => acc + p.window_pnl, 0);
    const wins = pts.filter((p) => p.window_pnl > 0).length;
    const losses = pts.filter((p) => p.window_pnl < 0).length;
    return { key: lastKey, pnl, wins, losses, count: pts.length };
  }, [curve]);

  const maxDrawdown = React.useMemo(
    () => curve.reduce((m, p) => Math.max(m, Math.abs(p.drawdown)), 0),
    [curve]
  );
  const currentDrawdown =
    curve.length > 0 ? Math.abs(curve[curve.length - 1].drawdown) : 0;

  const hasSelection = selectedStrategies.size > 0;
  const selectedStrategyObjs = React.useMemo(
    () =>
      hasSelection
        ? chartStrategyList.filter((s) => selectedStrategies.has(s.strategy_id))
        : [],
    [hasSelection, chartStrategyList, selectedStrategies]
  );
  const selectedPoolUsdc = React.useMemo(
    () => selectedStrategyObjs.reduce((acc, s) => acc + s.pool_usdc, 0),
    [selectedStrategyObjs]
  );
  const selectedWeightPct = React.useMemo(
    () =>
      selectedStrategyObjs.reduce((acc, s) => acc + s.dynamic_weight_pct, 0),
    [selectedStrategyObjs]
  );

  return (
    <div className="space-y-5">
      {/* 顶部 KPI 统计卡片行 */}
      <section
        aria-label="关键绩效指标"
        className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-5"
      >
        <StatTile
          label={hasSelection ? "已选资金池" : "总权益"}
          icon={PiggyBank}
          loading={loading || !kpis}
          spark={
            hasSelection
              ? curve.length > 1
                ? curve.map((p) => p.cumulative_pnl)
                : undefined
              : curve.length > 1
                ? curve.map(
                    (p) =>
                      p.cumulative_pnl +
                      (kpis?.wallet_equity_usdc ?? 0) -
                      (curve[curve.length - 1]?.cumulative_pnl ?? 0)
                  )
                : undefined
          }
          sparkColor="var(--chart-cat-1)"
          sub={
            hasSelection
              ? selectedStrategyObjs.length === 1
                ? `${selectedStrategyObjs[0].label} · 占比 ${formatPct(selectedWeightPct)}`
                : `已选 ${selectedStrategies.size} 个策略 · 占比 ${formatPct(selectedWeightPct)}`
              : kpis
                ? `已分配 ${formatPct(kpis.allocated_pct)} · 闲置 ${formatPct(kpis.idle_cash_pct)}`
                : undefined
          }
        >
          {hasSelection
            ? formatUsd(selectedPoolUsdc, { decimals: 0 })
            : kpis
              ? formatUsd(kpis.wallet_equity_usdc, { decimals: 0 })
              : "—"}
        </StatTile>

        <StatTile
          label="累计净盈亏"
          icon={kpis && kpis.net_pnl < 0 ? TrendingDown : TrendingUp}
          loading={loading || !kpis}
          spark={curve.length > 1 ? curve.map((p) => p.cumulative_pnl) : undefined}
          sub={
            kpis ? (
              <span className={pnlColorClass(kpis.roi_pct)}>
                ROI {formatPct(kpis.roi_pct, { signed: true })}
                {hasSelection
                  ? kpis.paper_net_pnl !== 0 && kpis.live_net_pnl === 0
                    ? ` · 纸盘 ${formatUsd(kpis.paper_net_pnl, { signed: true })}`
                    : ` · 实盘 ${formatUsd(kpis.live_net_pnl, { signed: true })}`
                  : ` · 实盘 ${formatUsd(kpis.live_net_pnl, { signed: true })}`}
              </span>
            ) : undefined
          }
        >
          {kpis ? (
            <span className={pnlColorClass(kpis.net_pnl)}>
              {formatUsd(kpis.net_pnl, { signed: true })}
            </span>
          ) : (
            "—"
          )}
        </StatTile>

        <StatTile
          label="当日盈亏"
          icon={Target}
          loading={loading}
          sub={
            dayStats
              ? `${dayStats.count} 窗 · ${dayStats.wins}胜 / ${dayStats.losses}负`
              : "尚无结算"
          }
        >
          {dayStats ? (
            <span className={pnlColorClass(dayStats.pnl)}>
              {formatUsd(dayStats.pnl, { signed: true })}
            </span>
          ) : (
            "—"
          )}
        </StatTile>

        <StatTile
          label="胜率"
          icon={Target}
          loading={loading || !kpis}
          sub={
            kpis
              ? `${formatInt(kpis.wins)}胜 / ${formatInt(kpis.losses)}负 · PF ${
                  kpis.profit_factor !== null ? kpis.profit_factor.toFixed(2) : "—"
                }`
              : undefined
          }
        >
          {kpis ? formatPct(kpis.win_rate_pct) : "—"}
        </StatTile>

        <StatTile
          label="最大回撤"
          icon={TrendingDown}
          loading={loading}
          sub={`当前回撤 ${formatUsd(currentDrawdown)}`}
        >
          <span className="text-rose-600 dark:text-rose-400">
            {curve.length > 0 ? formatUsd(maxDrawdown) : "—"}
          </span>
        </StatTile>
      </section>

      {/* BTC 走势 + 策略下单标注（右栏列表点击筛选） */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-4">
        <Card className="xl:col-span-3">
          <CardHeader className="flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <CardTitle>BTC 走势与策略行动</CardTitle>
              <CardDescription>
                Binance 现货 {CHART_PRESETS[chartRangeKey].interval} 收盘 · 圆点为策略下单（策略色，含实盘 + 纸盘，悬停看结果）
              </CardDescription>
            </div>
            <Tabs
              value={chartRangeKey}
              onValueChange={(v) => setChartRangeKey(v as ChartRangeKey)}
            >
              <TabsList>
                <TabsTrigger value="1h" className="font-mono text-[11px]">
                  1h
                </TabsTrigger>
                <TabsTrigger value="6h" className="font-mono text-[11px]">
                  6h
                </TabsTrigger>
                <TabsTrigger value="24h" className="font-mono text-[11px]">
                  24h
                </TabsTrigger>
                <TabsTrigger value="3d" className="font-mono text-[11px]">
                  3d
                </TabsTrigger>
              </TabsList>
            </Tabs>
          </CardHeader>
          <CardContent>
            {klines.length === 0 ? (
              <Skeleton className="h-[340px] w-full rounded-lg" />
            ) : (
              <BtcPriceChart klines={klines} actions={chartActions} height={340} />
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center justify-between gap-2">
              <CardTitle>策略列表</CardTitle>
              {selectedStrategies.size > 0 && (
                <button
                  type="button"
                  onClick={() => setSelectedStrategies(new Set())}
                  className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline cursor-pointer"
                >
                  <RotateCcw className="h-3 w-3" strokeWidth={1.75} />
                  全部显示
                </button>
              )}
            </div>
            <CardDescription>
              点击切换该策略的下单标注（可多选；未选 = 全部显示）
            </CardDescription>
          </CardHeader>
          <CardContent>
            {chartStrategyList.length === 0 ? (
              <div className="space-y-2">
                {Array.from({ length: 5 }).map((_, i) => (
                  <Skeleton key={i} className="h-11 w-full rounded-lg" />
                ))}
              </div>
            ) : (
              <div className="max-h-[400px] space-y-1.5 overflow-y-auto pr-1">
                {chartStrategyList.map((s) => {
                  const active =
                    selectedStrategies.size === 0 ||
                    selectedStrategies.has(s.strategy_id);
                  const count = fillsByStrategy.get(s.strategy_id) ?? 0;
                  return (
                    <button
                      key={s.strategy_id}
                      type="button"
                      onClick={() => toggleStrategyFilter(s.strategy_id)}
                      aria-pressed={active}
                      className={`flex w-full items-center gap-2 rounded-lg border px-2.5 py-2 text-left transition cursor-pointer ${
                        active
                          ? "border-primary/40 bg-primary/5"
                          : "border-border/60 opacity-55 hover:opacity-90"
                      }`}
                    >
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{
                          backgroundColor:
                            strategyColorById.get(s.strategy_id) ?? palette.neutral,
                        }}
                      />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-xs font-medium text-foreground">
                          {s.label}
                        </span>
                        <span className="block truncate font-mono text-[10px] text-muted-foreground">
                          {s.strategy_id} · {s.mode} · {s.market || `${s.symbol} ${s.timeframe}`}
                        </span>
                      </span>
                      <Badge variant="outline" className="shrink-0 font-mono text-[10px] tabular-nums">
                        {formatInt(count)} 笔
                      </Badge>
                      {active && (
                        <Check className="h-3.5 w-3.5 shrink-0 text-primary" strokeWidth={2} />
                      )}
                    </button>
                  );
                })}
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      {/* 权益曲线 + 资金分配 */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader className="flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <CardTitle>累计权益曲线</CardTitle>
              <CardDescription>
                Polymarket 二元窗口已实现盈亏轨迹（北京时间）
                {mode === "ALL" && " · 虚线为实盘 / 纸盘拆分"}
              </CardDescription>
            </div>
            <Tabs
              value={mode}
              onValueChange={(v) => setMode(v as ModeFilter)}
            >
              <TabsList>
                <TabsTrigger value="ALL" className="font-mono text-[11px]">
                  全部
                </TabsTrigger>
                <TabsTrigger value="LIVE" className="font-mono text-[11px]">
                  实盘
                </TabsTrigger>
                <TabsTrigger value="PAPER" className="font-mono text-[11px]">
                  纸盘
                </TabsTrigger>
              </TabsList>
            </Tabs>
          </CardHeader>
          <CardContent>
            {loading || !data ? (
              <Skeleton className="h-[300px] w-full rounded-lg" />
            ) : (
              <EquityCurveChart
                data={data.equity_curve}
                height={300}
                accent={mode === "PAPER" ? "cyan" : undefined}
                split={mode === "ALL"}
              />
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>资金分配</CardTitle>
            <CardDescription>
              各策略资金池占比与闲置 USDC 储备
            </CardDescription>
          </CardHeader>
          <CardContent>
            {loading || !data ? (
              <Skeleton className="h-[260px] w-full rounded-lg" />
            ) : (
              <AllocationDonutChart
                strategies={data.strategies}
                walletEquityUsdc={kpis?.wallet_equity_usdc ?? null}
                idleCashPct={kpis?.idle_cash_pct ?? 0}
                height={280}
              />
            )}
          </CardContent>
        </Card>
      </div>

      {/* 策略盈亏对比 + 回撤曲线 */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader className="flex-row items-center justify-between">
            <div>
              <CardTitle>策略盈亏对比</CardTitle>
              <CardDescription>
                按净盈亏排序，绿色盈利 / 红色亏损（前 12 个策略）
              </CardDescription>
            </div>
            <Link
              href="/strategies"
              className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline cursor-pointer"
            >
              全部策略
              <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.75} />
            </Link>
          </CardHeader>
          <CardContent>
            {loading || !data ? (
              <Skeleton className="h-[300px] w-full rounded-lg" />
            ) : (
              <StrategyPnlBarChart strategies={data.strategies} height={300} />
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>回撤曲线</CardTitle>
            <CardDescription>
              权益高点以来的逐点回撤深度
            </CardDescription>
          </CardHeader>
          <CardContent>
            {loading || !data ? (
              <Skeleton className="h-[300px] w-full rounded-lg" />
            ) : (
              <DrawdownChart data={data.equity_curve} height={300} />
            )}
          </CardContent>
        </Card>
      </div>

      {/* 策略运行卡片墙（明细，默认折叠） */}
      <CollapsibleCard
        title="策略运行"
        description="实盘和纸盘分开。出手率按当前模式的全部结算窗计算。胜率标了「近期」时，只覆盖当前考核样本。"
      >
        {loading || !data ? (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
              {Array.from({ length: 6 }).map((_, i) => (
                <Skeleton key={i} className="h-40 w-full" />
              ))}
            </div>
          ) : data.strategies.length === 0 ? (
            <div className="py-8 text-center font-mono text-xs text-muted-foreground">
              当前筛选下没有策略
            </div>
          ) : (
            <StrategyBoard
              strategies={data.strategies}
              onSelect={(id) =>
                router.push(`/strategies?selected=${encodeURIComponent(id)}`)
              }
            />
          )}
      </CollapsibleCard>

      {/* 策略矩阵表（明细，默认折叠） */}
      <CollapsibleCard
        titleIcon={<Layers className="h-4 w-4 text-primary" strokeWidth={1.75} />}
        title="策略矩阵"
        description="点击任意策略行查看完整遥测、成交与参数清单"
        contentClassName="px-0 pb-2"
        headerExtra={
          <Link
            href="/strategies"
            className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline cursor-pointer"
          >
            查看全部
            <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.75} />
          </Link>
        }
      >
        {loading || !data ? (
            <div className="space-y-2 px-5 pb-4">
              {Array.from({ length: 5 }).map((_, i) => (
                <Skeleton key={i} className="h-9 w-full" />
              ))}
            </div>
          ) : data.strategies.length === 0 ? (
            <div className="px-5 py-8 text-center font-mono text-xs text-muted-foreground">
              当前筛选下没有策略
            </div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>策略</TableHead>
                  <TableHead>市场</TableHead>
                  <TableHead>模式</TableHead>
                  <TableHead>行情源</TableHead>
                  <TableHead>风险等级</TableHead>
                  <TableHead className="w-[170px]">动态分配</TableHead>
                  <TableHead className="text-right">胜 / 负</TableHead>
                  <TableHead className="text-right">出手率</TableHead>
                  <TableHead className="text-right">净盈亏</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.strategies.map((s) => (
                  <TableRow
                    key={s.strategy_id}
                    onClick={() =>
                      router.push(
                        `/strategies?selected=${encodeURIComponent(s.strategy_id)}`
                      )
                    }
                    className="cursor-pointer"
                  >
                    <TableCell>
                      <div className="font-medium text-foreground">
                        {s.label}
                      </div>
                      <div className="font-mono text-[10px] text-muted-foreground">
                        {s.strategy_id}
                      </div>
                    </TableCell>
                    <TableCell className="font-mono text-xs text-muted-foreground">
                      {s.market || `${s.symbol} ${s.timeframe}`}
                    </TableCell>
                    <TableCell>
                      <ModeBadge mode={s.mode} />
                    </TableCell>
                    <TableCell>
                      <FeedBadge strategy={s} />
                    </TableCell>
                    <TableCell>
                      <RiskTierBadge tier={s.risk_tier} />
                    </TableCell>
                    <TableCell>
                      <div className="flex items-center gap-2">
                        <Progress
                          value={Math.min(100, s.dynamic_weight_pct * 3)}
                          className="h-1.5 flex-1"
                          indicatorClassName={
                            s.risk_tier === "PROFIT"
                              ? "bg-emerald-500"
                              : s.risk_tier === "SMALL_LOSS"
                                ? "bg-amber-500"
                                : s.risk_tier === "DEMOTED_PAPER"
                                  ? "bg-rose-500"
                                  : "bg-cyan-500"
                          }
                        />
                        <span className="w-11 text-right font-mono text-[11px] tabular-nums text-foreground">
                          {formatPct(s.dynamic_weight_pct)}
                        </span>
                      </div>
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
                      {formatInt(s.wins)}/{formatInt(s.losses)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs text-foreground">
                      <ParticipationText strategy={s} />
                    </TableCell>
                    <TableCell
                      className={`text-right font-mono text-xs font-semibold tabular-nums ${pnlColorClass(s.net_pnl)}`}
                    >
                      {formatUsd(s.net_pnl, { signed: true })}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
      </CollapsibleCard>

      {/* 底部双栏：最近结算窗口 + 开放检查点（明细，默认折叠） */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        {/* 最近结算窗口 */}
        <CollapsibleCard
          title="最近结算窗口"
          description="最新决出的二元结果与已实现净盈亏"
          contentClassName="px-0 pb-2"
          headerExtra={
            <Link
              href="/trades"
              className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline cursor-pointer"
            >
              完整台账
              <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.75} />
            </Link>
          }
        >
          {loading || !data ? (
              <div className="space-y-2 px-5 pb-4">
                {Array.from({ length: 4 }).map((_, i) => (
                  <Skeleton key={i} className="h-8 w-full" />
                ))}
              </div>
            ) : data.recent_windows.length === 0 ? (
              <div className="px-5 py-8 text-center font-mono text-xs text-muted-foreground">
                当前模式下没有已结算窗口
              </div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>时间（北京）</TableHead>
                    <TableHead>策略</TableHead>
                    <TableHead>赢家</TableHead>
                    <TableHead className="text-right">成本</TableHead>
                    <TableHead className="text-right">净盈亏</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {data.recent_windows.slice(0, 7).map((w, idx) => (
                    <TableRow key={w.window_id ?? `${w.condition_id}-${idx}`}>
                      <TableCell className="font-mono text-[11px] tabular-nums text-muted-foreground whitespace-nowrap">
                        {w.ts_bj}
                      </TableCell>
                      <TableCell>
                        <div className="flex items-center gap-1.5">
                          <span className="truncate font-medium text-foreground">
                            {w.strategy_label || w.strategy_id}
                          </span>
                          <ModeBadge mode={w.mode} />
                        </div>
                      </TableCell>
                      <TableCell>
                        <OutcomeBadge outcome={w.winner} />
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
                        {formatUsd(w.cost_usdc)}
                      </TableCell>
                      <TableCell
                        className={`text-right font-mono text-xs font-semibold tabular-nums ${pnlColorClass(w.net_pnl)}`}
                      >
                        {formatUsd(w.net_pnl, { signed: true })}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
        </CollapsibleCard>

        {/* 开放检查点 */}
        <CollapsibleCard
          title="开放检查点"
          description="在途二元库存、合并份额对 & 待赎回余额"
          contentClassName="px-0 pb-2"
          headerExtra={
            <Badge variant="cyan" className="font-mono text-[10px]">
              {data ? `${data.open_checkpoints.length} 个活跃` : "—"}
            </Badge>
          }
        >
          {loading || !data ? (
              <div className="space-y-2 px-5 pb-4">
                {Array.from({ length: 3 }).map((_, i) => (
                  <Skeleton key={i} className="h-10 w-full" />
                ))}
              </div>
            ) : data.open_checkpoints.length === 0 ? (
              <div className="px-5 py-8 text-center font-mono text-xs text-muted-foreground">
                当前没有在途库存检查点
              </div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>策略</TableHead>
                    <TableHead className="text-right">UP / DN 份额</TableHead>
                    <TableHead className="text-right">合并</TableHead>
                    <TableHead className="text-right">VWAP（U/D）</TableHead>
                    <TableHead className="text-right">待赎回</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {data.open_checkpoints.map((cp, idx) => (
                    <TableRow key={`${cp.strategy_id}-${cp.condition_id}-${idx}`}>
                      <TableCell>
                        <div className="font-medium text-foreground">
                          {cp.strategy_label || cp.strategy_id}
                        </div>
                        <div className="font-mono text-[10px] text-muted-foreground">
                          {cp.symbol} · {formatShortId(cp.condition_id)}
                        </div>
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums">
                        <span className="text-emerald-600 dark:text-emerald-400">
                          {formatShares(cp.up_shares, 0)}
                        </span>
                        <span className="mx-1 text-muted-foreground">/</span>
                        <span className="text-rose-600 dark:text-rose-400">
                          {formatShares(cp.dn_shares, 0)}
                        </span>
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-cyan-700 dark:text-cyan-300">
                        {formatShares(cp.merged_shares, 1)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-[11px] tabular-nums text-muted-foreground whitespace-nowrap">
                        {cp.up_vwap !== undefined ? formatPrice(cp.up_vwap) : "—"}
                        {" / "}
                        {cp.dn_vwap !== undefined ? formatPrice(cp.dn_vwap) : "—"}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs font-semibold tabular-nums text-emerald-700 dark:text-emerald-400">
                        {formatUsd(cp.pending_redeem_usdc)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
        </CollapsibleCard>
      </div>
    </div>
  );
}
