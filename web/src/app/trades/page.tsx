"use client";

import * as React from "react";
import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import {
  fetchCheckpoints,
  fetchStrategies,
  fetchTrades,
} from "@/lib/api";
import type {
  CheckpointsResponse,
  ModeFilter,
  StrategySummary,
  TradesResponse,
} from "@/lib/types";
import {
  formatInt,
  formatPrice,
  formatShares,
  formatShortId,
  formatUsd,
  pnlColorClass,
} from "@/lib/format";
import { useTerminal } from "@/components/providers";
import {
  LiquidityBadge,
  ModeBadge,
  OutcomeBadge,
} from "@/components/shared/telemetry-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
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

type LedgerTab = "windows" | "fills" | "checkpoints";
const PAGE_SIZE = 25;

export default function TradesPage() {
  const { refreshTick, setDataSource, setIsRefreshing, markUpdated } =
    useTerminal();

  const [tab, setTab] = React.useState<LedgerTab>("windows");
  const [mode, setMode] = React.useState<ModeFilter>("ALL");
  const [strategyId, setStrategyId] = React.useState<string>("ALL");
  const [symbol, setSymbol] = React.useState<string>("ALL");
  const [queryInput, setQueryInput] = React.useState<string>("");
  const [debouncedQuery, setDebouncedQuery] = React.useState<string>("");
  const [offset, setOffset] = React.useState<number>(0);

  const [strategies, setStrategies] = React.useState<StrategySummary[]>([]);
  const [tradesData, setTradesData] = React.useState<TradesResponse | null>(
    null
  );
  const [checkpointsData, setCheckpointsData] =
    React.useState<CheckpointsResponse | null>(null);
  const [loading, setLoading] = React.useState(true);

  React.useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedQuery(queryInput);
      setOffset(0);
    }, 220);
    return () => window.clearTimeout(timer);
  }, [queryInput]);

  React.useEffect(() => {
    fetchStrategies().then((res) => {
      setStrategies(res.strategies);
    });
  }, []);

  React.useEffect(() => {
    let active = true;
    setIsRefreshing(true);
    setLoading(true);

    if (tab === "checkpoints") {
      fetchCheckpoints()
        .then((res) => {
          if (!active) return;
          setCheckpointsData(res);
          setDataSource(res.data_source);
          markUpdated();
        })
        .finally(() => {
          if (!active) return;
          setLoading(false);
          setIsRefreshing(false);
        });
    } else {
      fetchTrades({
        tab,
        mode,
        strategy_id: strategyId,
        symbol,
        q: debouncedQuery,
        limit: PAGE_SIZE,
        offset,
      })
        .then((res) => {
          if (!active) return;
          setTradesData(res);
          setDataSource(res.data_source);
          markUpdated();
        })
        .finally(() => {
          if (!active) return;
          setLoading(false);
          setIsRefreshing(false);
        });
    }

    return () => {
      active = false;
    };
  }, [
    tab,
    mode,
    strategyId,
    symbol,
    debouncedQuery,
    offset,
    refreshTick,
    setDataSource,
    setIsRefreshing,
    markUpdated,
  ]);

  const filteredCheckpoints = React.useMemo(() => {
    const list = checkpointsData?.checkpoints ?? [];
    const q = debouncedQuery.trim().toLowerCase();
    return list.filter((cp) => {
      if (mode !== "ALL" && cp.mode.toUpperCase() !== mode) return false;
      if (strategyId !== "ALL" && cp.strategy_id !== strategyId) return false;
      if (symbol !== "ALL" && cp.symbol.toUpperCase() !== symbol) return false;
      if (q) {
        const hay = `${cp.condition_id} ${cp.strategy_id} ${cp.strategy_label ?? ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [checkpointsData, mode, strategyId, symbol, debouncedQuery]);

  const total = tradesData?.total ?? 0;
  const pageStart = total === 0 ? 0 : offset + 1;
  const pageEnd = Math.min(total, offset + PAGE_SIZE);

  return (
    <div className="space-y-5">
      {/* Top Tabs & Filter Bar */}
      <Card>
        <CardContent className="space-y-3 py-3.5">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <Tabs
              value={tab}
              onValueChange={(v) => {
                setTab(v as LedgerTab);
                setOffset(0);
              }}
            >
              <TabsList>
                <TabsTrigger value="windows">Settled Windows</TabsTrigger>
                <TabsTrigger value="fills">Execution Fills</TabsTrigger>
                <TabsTrigger value="checkpoints">Open Checkpoints</TabsTrigger>
              </TabsList>
            </Tabs>

            <div className="flex flex-wrap items-center gap-2">
              <Tabs
                value={mode}
                onValueChange={(v) => {
                  setMode(v as ModeFilter);
                  setOffset(0);
                }}
              >
                <TabsList>
                  <TabsTrigger value="ALL" className="font-mono text-[11px]">
                    ALL
                  </TabsTrigger>
                  <TabsTrigger value="LIVE" className="font-mono text-[11px]">
                    LIVE
                  </TabsTrigger>
                  <TabsTrigger value="PAPER" className="font-mono text-[11px]">
                    PAPER
                  </TabsTrigger>
                </TabsList>
              </Tabs>

              <Select
                value={strategyId}
                onValueChange={(v) => {
                  setStrategyId(v);
                  setOffset(0);
                }}
              >
                <SelectTrigger className="w-[172px]">
                  <SelectValue placeholder="All Strategies" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="ALL">All Strategies</SelectItem>
                  {strategies.map((s) => (
                    <SelectItem key={s.strategy_id} value={s.strategy_id}>
                      {s.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>

              <Select
                value={symbol}
                onValueChange={(v) => {
                  setSymbol(v);
                  setOffset(0);
                }}
              >
                <SelectTrigger className="w-[100px] font-mono">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="ALL">ALL</SelectItem>
                  <SelectItem value="BTC">BTC</SelectItem>
                  <SelectItem value="ETH">ETH</SelectItem>
                  <SelectItem value="SOL">SOL</SelectItem>
                </SelectContent>
              </Select>

              <div className="relative w-full sm:w-56">
                <Search
                  className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground"
                  strokeWidth={1.75}
                />
                <Input
                  value={queryInput}
                  onChange={(e) => setQueryInput(e.target.value)}
                  placeholder="Condition ID or Order ID…"
                  className="pl-8 font-mono text-[11px]"
                />
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Main Ledger Table */}
      <Card>
        <CardHeader className="flex-row items-center justify-between">
          <div>
            <CardTitle>
              {tab === "windows"
                ? "Settled Binary Windows"
                : tab === "fills"
                  ? "CLOB Execution Fills (100% Buy-Only)"
                  : "Live Open Inventory Checkpoints"}
            </CardTitle>
            <CardDescription>
              {tab === "windows"
                ? "Resolved condition outcomes, merged inventory recycling & net window PnL"
                : tab === "fills"
                  ? "Every filled Polymarket buy order with maker/taker liquidity attribution"
                  : "Unsettled active windows with current Up/Down shares and pending relayer redemptions"}
            </CardDescription>
          </div>
          <Badge variant="outline" className="font-mono text-[11px]">
            {tab === "checkpoints"
              ? `${filteredCheckpoints.length} active`
              : `${formatInt(total)} records`}
          </Badge>
        </CardHeader>

        <CardContent className="px-0 pb-2">
          {loading ? (
            <div className="space-y-2 px-5 pb-4">
              {Array.from({ length: 7 }).map((_, i) => (
                <Skeleton key={i} className="h-9 w-full" />
              ))}
            </div>
          ) : tab === "windows" ? (
            !tradesData || tradesData.windows.length === 0 ? (
              <div className="px-5 py-12 text-center font-mono text-xs text-muted-foreground">
                No settled windows match the active filters
              </div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>Time (BJ)</TableHead>
                    <TableHead>Strategy</TableHead>
                    <TableHead>Symbol</TableHead>
                    <TableHead>Condition ID</TableHead>
                    <TableHead>Winner</TableHead>
                    <TableHead className="text-right">UP / DN Sh</TableHead>
                    <TableHead className="text-right">Merged</TableHead>
                    <TableHead className="text-right">Cost</TableHead>
                    <TableHead className="text-right">Net PnL</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {tradesData.windows.map((w, idx) => (
                    <TableRow key={w.window_id ?? `${w.condition_id}-${idx}`}>
                      <TableCell className="font-mono text-[11px] tabular-nums text-muted-foreground whitespace-nowrap">
                        {w.ts_bj}
                      </TableCell>
                      <TableCell>
                        <div className="flex items-center gap-1.5">
                          <span className="font-medium text-foreground whitespace-nowrap">
                            {w.strategy_label || w.strategy_id}
                          </span>
                          <ModeBadge mode={w.mode} />
                        </div>
                      </TableCell>
                      <TableCell className="font-mono text-xs text-foreground">
                        {w.symbol}
                        {w.timeframe ? ` ${w.timeframe}` : ""}
                      </TableCell>
                      <TableCell className="font-mono text-[11px] text-muted-foreground">
                        {formatShortId(w.condition_id, 8, 6)}
                      </TableCell>
                      <TableCell>
                        <OutcomeBadge outcome={w.winner} />
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums whitespace-nowrap">
                        <span className="text-emerald-600 dark:text-emerald-400">
                          {formatShares(w.up_shares ?? 0, 0)}
                        </span>
                        <span className="mx-1 text-muted-foreground">/</span>
                        <span className="text-rose-600 dark:text-rose-400">
                          {formatShares(w.dn_shares ?? 0, 0)}
                        </span>
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-cyan-700 dark:text-cyan-300">
                        {formatShares(w.merged_shares ?? 0, 1)}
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
            )
          ) : tab === "fills" ? (
            !tradesData || tradesData.fills.length === 0 ? (
              <div className="px-5 py-12 text-center font-mono text-xs text-muted-foreground">
                No execution fills match the active filters
              </div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>Time (BJ)</TableHead>
                    <TableHead>Strategy</TableHead>
                    <TableHead>Order / Condition</TableHead>
                    <TableHead>Side</TableHead>
                    <TableHead>Outcome</TableHead>
                    <TableHead>Liquidity</TableHead>
                    <TableHead className="text-right">Price</TableHead>
                    <TableHead className="text-right">Shares</TableHead>
                    <TableHead className="text-right">Notional</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {tradesData.fills.map((f, idx) => (
                    <TableRow key={f.fill_id ?? `${f.order_id}-${idx}`}>
                      <TableCell className="font-mono text-[11px] tabular-nums text-muted-foreground whitespace-nowrap">
                        {f.ts_bj}
                      </TableCell>
                      <TableCell>
                        <div className="flex items-center gap-1.5">
                          <span className="font-medium text-foreground whitespace-nowrap">
                            {f.strategy_label || f.strategy_id}
                          </span>
                          <ModeBadge mode={f.mode} />
                        </div>
                      </TableCell>
                      <TableCell className="font-mono text-[11px]">
                        <div className="text-foreground">
                          {formatShortId(f.order_id, 8, 5)}
                        </div>
                        <div className="text-[10px] text-muted-foreground">
                          {f.symbol} · {formatShortId(f.condition_id, 6, 4)}
                        </div>
                      </TableCell>
                      <TableCell>
                        <Badge variant="emerald" className="font-mono text-[10px]">
                          {f.side || "BUY"}
                        </Badge>
                      </TableCell>
                      <TableCell>
                        <OutcomeBadge outcome={f.outcome} />
                      </TableCell>
                      <TableCell>
                        <LiquidityBadge liquidity={f.liquidity} />
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-foreground">
                        {formatPrice(f.price)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-foreground">
                        {formatShares(f.shares, 1)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs font-medium tabular-nums text-foreground">
                        {formatUsd(f.notional_usdc)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )
          ) : filteredCheckpoints.length === 0 ? (
            <div className="px-5 py-12 text-center font-mono text-xs text-muted-foreground">
              No open inventory checkpoints match the active filters
            </div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>Strategy</TableHead>
                  <TableHead>Symbol</TableHead>
                  <TableHead>Condition ID</TableHead>
                  <TableHead className="text-right">UP Shares</TableHead>
                  <TableHead className="text-right">DN Shares</TableHead>
                  <TableHead className="text-right">Merged</TableHead>
                  <TableHead className="text-right">VWAP (UP / DN)</TableHead>
                  <TableHead className="text-right">Pending Redeem</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {filteredCheckpoints.map((cp, idx) => (
                  <TableRow key={`${cp.strategy_id}-${cp.condition_id}-${idx}`}>
                    <TableCell>
                      <div className="flex items-center gap-1.5">
                        <span className="font-medium text-foreground">
                          {cp.strategy_label || cp.strategy_id}
                        </span>
                        <ModeBadge mode={cp.mode} />
                      </div>
                    </TableCell>
                    <TableCell className="font-mono text-xs">
                      {cp.symbol}
                      {cp.timeframe ? ` ${cp.timeframe}` : ""}
                    </TableCell>
                    <TableCell className="font-mono text-[11px] text-muted-foreground">
                      {formatShortId(cp.condition_id, 8, 6)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-emerald-600 dark:text-emerald-400">
                      {formatShares(cp.up_shares, 1)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-rose-600 dark:text-rose-400">
                      {formatShares(cp.dn_shares, 1)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-cyan-700 dark:text-cyan-300">
                      {formatShares(cp.merged_shares, 1)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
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
        </CardContent>

        {/* Pagination Controls */}
        {tab !== "checkpoints" && (
          <div className="flex items-center justify-between border-t border-border px-5 py-3">
            <span className="font-mono text-[11px] tabular-nums text-muted-foreground">
              Showing {pageStart}–{pageEnd} of {formatInt(total)}
            </span>
            <div className="flex items-center gap-2">
              <Button
                variant="outline"
                size="sm"
                disabled={offset === 0 || loading}
                onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
              >
                <ChevronLeft className="h-3.5 w-3.5" strokeWidth={1.75} />
                Previous
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={offset + PAGE_SIZE >= total || loading}
                onClick={() => setOffset((o) => o + PAGE_SIZE)}
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.75} />
              </Button>
            </div>
          </div>
        )}
      </Card>
    </div>
  );
}
