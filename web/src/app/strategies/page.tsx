"use client";

import * as React from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { Search, SlidersHorizontal } from "lucide-react";
import { fetchStrategies } from "@/lib/api";
import type { StrategiesResponse, StrategySummary } from "@/lib/types";
import {
  formatInt,
  formatPct,
  formatUsd,
  pnlColorClass,
} from "@/lib/format";
import { useTerminal } from "@/components/providers";
import {
  FeedBadge,
  ModeBadge,
  RiskTierBadge,
} from "@/components/shared/telemetry-badges";
import { StrategyBoard, ParticipationText } from "@/components/strategies/strategy-board";
import { StrategyInspectorSheet } from "@/components/strategies/strategy-inspector-sheet";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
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

type FeedFilter = "ALL" | "ZERO_BINANCE" | "BINANCE_BTC";

function isBinanceFeed(s: StrategySummary): boolean {
  if (s.uses_binance !== undefined) return s.uses_binance;
  if (s.feed_type) {
    const low = s.feed_type.toLowerCase();
    return low.includes("binance") && !low.includes("zero");
  }
  return s.strategy_class !== "pure_poly";
}

function StrategiesContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const {
    refreshTick,
    setDataSource,
    setServiceName,
    setIsRefreshing,
    markUpdated,
  } = useTerminal();

  const [data, setData] = React.useState<StrategiesResponse | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [search, setSearch] = React.useState("");
  const [modeFilter, setModeFilter] = React.useState<"ALL" | "LIVE" | "PAPER">(
    "ALL"
  );
  const [feedFilter, setFeedFilter] = React.useState<FeedFilter>("ALL");

  const selectedFromUrl = searchParams.get("selected");
  const [selectedId, setSelectedId] = React.useState<string | null>(
    selectedFromUrl
  );

  React.useEffect(() => {
    setSelectedId(selectedFromUrl);
  }, [selectedFromUrl]);

  React.useEffect(() => {
    let active = true;
    setIsRefreshing(true);

    fetchStrategies()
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
  }, [refreshTick, setDataSource, setServiceName, setIsRefreshing, markUpdated]);

  const filtered = React.useMemo(() => {
    const list = data?.strategies ?? [];
    const q = search.trim().toLowerCase();
    return list.filter((s) => {
      if (modeFilter !== "ALL" && s.mode.toUpperCase() !== modeFilter) {
        return false;
      }
      if (feedFilter === "ZERO_BINANCE" && isBinanceFeed(s)) return false;
      if (feedFilter === "BINANCE_BTC" && !isBinanceFeed(s)) return false;
      if (q) {
        const hay =
          `${s.label} ${s.strategy_id} ${s.strategy_class} ${s.symbol} ${s.timeframe}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [data, search, modeFilter, feedFilter]);

  const selectedSummary = React.useMemo(
    () => data?.strategies.find((s) => s.strategy_id === selectedId) ?? null,
    [data, selectedId]
  );

  const openInspector = (id: string) => {
    setSelectedId(id);
    router.replace(`/strategies?selected=${encodeURIComponent(id)}`, {
      scroll: false,
    });
  };

  const closeInspector = () => {
    setSelectedId(null);
    router.replace("/strategies", { scroll: false });
  };

  return (
    <div className="space-y-5">
      {/* Filter Toolbar */}
      <Card>
        <CardContent className="flex flex-col gap-3 py-3.5 md:flex-row md:items-center md:justify-between">
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative w-full sm:w-64">
              <Search
                className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground"
                strokeWidth={1.75}
              />
              <Input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="搜索策略、类别、市场…"
                className="pl-8"
              />
            </div>

            <Tabs
              value={modeFilter}
              onValueChange={(v) =>
                setModeFilter(v as "ALL" | "LIVE" | "PAPER")
              }
            >
              <TabsList>
                <TabsTrigger value="ALL">
                  全部 ({data?.total ?? 0})
                </TabsTrigger>
                <TabsTrigger value="LIVE">
                  实盘 ({data?.live_count ?? 0})
                </TabsTrigger>
                <TabsTrigger value="PAPER">
                  纸盘 ({data?.paper_count ?? 0})
                </TabsTrigger>
              </TabsList>
            </Tabs>

            <Select
              value={feedFilter}
              onValueChange={(v) => setFeedFilter(v as FeedFilter)}
            >
              <SelectTrigger className="w-[156px]">
                <span className="inline-flex items-center gap-1.5">
                  <SlidersHorizontal
                    className="h-3 w-3 text-muted-foreground"
                    strokeWidth={1.75}
                  />
                  <SelectValue />
                </span>
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="ALL">全部数据源</SelectItem>
                <SelectItem value="ZERO_BINANCE">零 Binance 依赖</SelectItem>
                <SelectItem value="BINANCE_BTC">Binance BTC 行情</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <div className="font-mono text-[11px] text-muted-foreground">
            显示 <strong className="text-foreground">{filtered.length}</strong>{" "}
            / {data?.total ?? 0} 个策略
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>策略运行</CardTitle>
          <CardDescription>
            出手率 = 有成交的结算窗 / 该策略当前模式下已结算的窗。没有结算记录时显示 —。标了「近期」的胜率和净盈亏只统计当前考核样本。
          </CardDescription>
        </CardHeader>
        <CardContent>
          {loading ? (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
              {Array.from({ length: 6 }).map((_, i) => (
                <Skeleton key={i} className="h-40 w-full" />
              ))}
            </div>
          ) : filtered.length === 0 ? (
            <div className="py-8 text-center font-mono text-xs text-muted-foreground">
              没有策略符合当前筛选条件
            </div>
          ) : (
            <StrategyBoard
              strategies={filtered}
              selectedId={selectedId}
              onSelect={openInspector}
            />
          )}
        </CardContent>
      </Card>

      {/* Fleet Table */}
      <Card>
        <CardHeader>
          <CardTitle>实盘与纸盘策略舰队</CardTitle>
          <CardDescription>
            点击任意行打开策略检视抽屉，查看权益曲线、近期成交与配置参数
            {data?.session_started_at_utc
              ? ` · 本轮自启动 ${new Date(data.session_started_at_utc).toLocaleTimeString("zh-CN", { hour12: false, hour: "2-digit", minute: "2-digit", timeZone: "Asia/Shanghai" })}（与 TG 汇总同口径）`
              : ""}
          </CardDescription>
        </CardHeader>
        <CardContent className="px-0 pb-2">
          {loading ? (
            <div className="space-y-2 px-5 pb-4">
              {Array.from({ length: 6 }).map((_, i) => (
                <Skeleton key={i} className="h-11 w-full" />
              ))}
            </div>
          ) : filtered.length === 0 ? (
            <div className="px-5 py-12 text-center font-mono text-xs text-muted-foreground">
              没有策略符合当前筛选条件
            </div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>策略</TableHead>
                  <TableHead>类别</TableHead>
                  <TableHead>市场</TableHead>
                  <TableHead>行情源</TableHead>
                  <TableHead className="w-[180px]">动态预算</TableHead>
                  <TableHead>风险等级</TableHead>
                  <TableHead className="text-right">胜 / 负</TableHead>
                  <TableHead className="text-right">出手率</TableHead>
                  <TableHead className="text-right">ROI</TableHead>
                  <TableHead className="text-right">近期盈亏</TableHead>
                  <TableHead className="text-right">回撤</TableHead>
                  <TableHead className="text-right">净盈亏</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {filtered.map((s) => (
                  <TableRow
                    key={s.strategy_id}
                    onClick={() => openInspector(s.strategy_id)}
                    className={`cursor-pointer ${selectedId === s.strategy_id ? "bg-accent/60" : ""}`}
                  >
                    <TableCell>
                      <div className="flex items-center gap-1.5">
                        <span className="font-medium text-foreground">
                          {s.label}
                        </span>
                        <ModeBadge mode={s.mode} />
                      </div>
                      <div className="font-mono text-[10px] text-muted-foreground">
                        {s.strategy_id}
                      </div>
                    </TableCell>
                    <TableCell>
                      <Badge variant="outline" className="font-mono text-[10px]">
                        {s.strategy_class}
                      </Badge>
                    </TableCell>
                    <TableCell className="font-mono text-xs text-foreground whitespace-nowrap">
                      {s.market || `${s.symbol} ${s.timeframe}`}
                    </TableCell>
                    <TableCell>
                      <FeedBadge strategy={s} />
                    </TableCell>
                    <TableCell>
                      <div className="space-y-1">
                        <div className="flex items-center justify-between font-mono text-[11px] tabular-nums">
                          <span className="text-foreground">
                            {formatPct(s.dynamic_weight_pct)}
                          </span>
                          <span className="text-muted-foreground">
                            {formatUsd(s.pool_usdc, { decimals: 0 })}
                          </span>
                        </div>
                        <Progress
                          value={Math.min(100, s.dynamic_weight_pct * 3)}
                          className="h-1.5"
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
                      </div>
                    </TableCell>
                    <TableCell>
                      <RiskTierBadge tier={s.risk_tier} />
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground whitespace-nowrap">
                      {formatInt(s.wins)}/{formatInt(s.losses)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs text-foreground">
                      <ParticipationText strategy={s} />
                    </TableCell>
                    <TableCell
                      className={`text-right font-mono text-xs tabular-nums ${pnlColorClass(s.roi_pct)}`}
                    >
                      {formatPct(s.roi_pct, { signed: true })}
                    </TableCell>
                    <TableCell
                      className={`text-right font-mono text-xs tabular-nums ${pnlColorClass(s.rolling_pnl ?? 0)}`}
                    >
                      {formatUsd(s.rolling_pnl ?? 0, { signed: true })}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-rose-600 dark:text-rose-400">
                      {formatUsd(s.drawdown ?? 0)}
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
        </CardContent>
      </Card>

      <StrategyInspectorSheet
        strategyId={selectedId}
        fallbackSummary={selectedSummary}
        onClose={closeInspector}
      />
    </div>
  );
}

export default function StrategiesPage() {
  return (
    <React.Suspense
      fallback={
        <div className="space-y-4">
          <Skeleton className="h-14 w-full rounded-xl" />
          <Skeleton className="h-96 w-full rounded-xl" />
        </div>
      }
    >
      <StrategiesContent />
    </React.Suspense>
  );
}
