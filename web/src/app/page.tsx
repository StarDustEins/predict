"use client";

import * as React from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowUpRight,
  Cpu,
  Layers,
  Lock,
  Recycle,
  Target,
  TrendingUp,
} from "lucide-react";
import { fetchOverview } from "@/lib/api";
import type { ModeFilter, OverviewResponse } from "@/lib/types";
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
  FeedBadge,
  ModeBadge,
  OutcomeBadge,
  RiskTierBadge,
} from "@/components/shared/telemetry-badges";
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

export default function OverviewPage() {
  const router = useRouter();
  const {
    refreshTick,
    setDataSource,
    setServiceName,
    setIsRefreshing,
    markUpdated,
  } = useTerminal();

  const [mode, setMode] = React.useState<ModeFilter>("ALL");
  const [data, setData] = React.useState<OverviewResponse | null>(null);
  const [loading, setLoading] = React.useState<boolean>(true);

  React.useEffect(() => {
    let active = true;
    setIsRefreshing(true);

    fetchOverview(mode)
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
  }, [mode, refreshTick, setDataSource, setServiceName, setIsRefreshing, markUpdated]);

  const kpis = data?.kpis;

  return (
    <div className="space-y-5">
      {/* Top KPI Strip (4 Precision Cards) */}
      <section
        aria-label="Key performance metrics"
        className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4"
      >
        {/* KPI 1: Cumulative Net PnL */}
        <Card className="relative overflow-hidden">
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] font-medium uppercase tracking-wider">
              Cumulative Net PnL
            </CardDescription>
            <TrendingUp
              className="h-4 w-4 text-primary"
              strokeWidth={1.75}
            />
          </CardHeader>
          <CardContent>
            {loading || !kpis ? (
              <div className="space-y-2">
                <Skeleton className="h-7 w-28" />
                <Skeleton className="h-4 w-44" />
              </div>
            ) : (
              <>
                <div className="flex items-baseline gap-2">
                  <span
                    className={`font-mono text-2xl font-semibold tracking-tight tabular-nums ${pnlColorClass(kpis.net_pnl)}`}
                  >
                    {formatUsd(kpis.net_pnl, { signed: true })}
                  </span>
                  <Badge
                    variant={kpis.roi_pct >= 0 ? "emerald" : "rose"}
                    className="font-mono text-[10px]"
                  >
                    {formatPct(kpis.roi_pct, { signed: true })} ROI
                  </Badge>
                </div>
                <div className="mt-2.5 flex items-center gap-3 font-mono text-[11px] tabular-nums text-muted-foreground">
                  <span>
                    Live{" "}
                    <strong className={pnlColorClass(kpis.live_net_pnl)}>
                      {formatUsd(kpis.live_net_pnl, { signed: true })}
                    </strong>
                  </span>
                  <span className="text-border">·</span>
                  <span>
                    Paper{" "}
                    <strong className={pnlColorClass(kpis.paper_net_pnl)}>
                      {formatUsd(kpis.paper_net_pnl, { signed: true })}
                    </strong>
                  </span>
                </div>
              </>
            )}
          </CardContent>
        </Card>

        {/* KPI 2: Win Rate & Execution */}
        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] font-medium uppercase tracking-wider">
              Win Rate &amp; Execution
            </CardDescription>
            <Target className="h-4 w-4 text-primary" strokeWidth={1.75} />
          </CardHeader>
          <CardContent>
            {loading || !kpis ? (
              <div className="space-y-2">
                <Skeleton className="h-7 w-24" />
                <Skeleton className="h-4 w-44" />
              </div>
            ) : (
              <>
                <div className="flex items-baseline gap-2">
                  <span className="font-mono text-2xl font-semibold tracking-tight tabular-nums text-foreground">
                    {formatPct(kpis.win_rate_pct)}
                  </span>
                  <span className="font-mono text-xs tabular-nums text-muted-foreground">
                    {formatInt(kpis.wins)}W / {formatInt(kpis.losses)}L
                  </span>
                </div>
                <div className="mt-2.5 flex items-center gap-3 font-mono text-[11px] tabular-nums text-muted-foreground">
                  <span>
                    PF{" "}
                    <strong className="text-foreground">
                      {kpis.profit_factor !== null
                        ? kpis.profit_factor.toFixed(2)
                        : "—"}
                    </strong>
                  </span>
                  <span className="text-border">·</span>
                  <span>
                    Maker{" "}
                    <strong className="text-cyan-700 dark:text-cyan-300">
                      {formatPct(kpis.maker_ratio_pct)}
                    </strong>
                  </span>
                </div>
              </>
            )}
          </CardContent>
        </Card>

        {/* KPI 3: Capital & Recycling */}
        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] font-medium uppercase tracking-wider">
              Capital &amp; Recycling
            </CardDescription>
            <Recycle className="h-4 w-4 text-primary" strokeWidth={1.75} />
          </CardHeader>
          <CardContent>
            {loading || !kpis ? (
              <div className="space-y-2">
                <Skeleton className="h-7 w-28" />
                <Skeleton className="h-4 w-44" />
              </div>
            ) : (
              <>
                <div className="flex items-baseline gap-2">
                  <span className="font-mono text-2xl font-semibold tracking-tight tabular-nums text-foreground">
                    {formatPct(kpis.allocated_pct)}
                  </span>
                  <span className="font-mono text-xs tabular-nums text-muted-foreground">
                    / {formatUsd(kpis.wallet_equity_usdc, { decimals: 0 })}
                  </span>
                </div>
                <div className="mt-2.5 flex items-center justify-between font-mono text-[11px] tabular-nums text-muted-foreground">
                  <span>
                    Merged{" "}
                    <strong className="text-emerald-700 dark:text-emerald-400">
                      {formatShares(kpis.merged_shares, 0)} sh
                    </strong>
                  </span>
                  <span>Idle {formatPct(kpis.idle_cash_pct)}</span>
                </div>
              </>
            )}
          </CardContent>
        </Card>

        {/* KPI 4: Active Fleet */}
        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] font-medium uppercase tracking-wider">
              Active Fleet
            </CardDescription>
            <Cpu className="h-4 w-4 text-primary" strokeWidth={1.75} />
          </CardHeader>
          <CardContent>
            {loading || !kpis ? (
              <div className="space-y-2">
                <Skeleton className="h-7 w-28" />
                <Skeleton className="h-4 w-44" />
              </div>
            ) : (
              <>
                <div className="flex items-baseline gap-2">
                  <span className="font-mono text-2xl font-semibold tracking-tight tabular-nums text-foreground">
                    {formatInt(kpis.live_strategy_count)} Live
                  </span>
                  <span className="font-mono text-xs tabular-nums text-muted-foreground">
                    / {formatInt(kpis.paper_strategy_count)} Paper
                  </span>
                </div>
                <div className="mt-2.5 flex items-center justify-between font-mono text-[11px] tabular-nums text-muted-foreground">
                  <span>
                    Checkpoints{" "}
                    <strong className="text-foreground">
                      {formatInt(kpis.open_checkpoints)}
                    </strong>
                  </span>
                  <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-400">
                    <Lock className="h-3 w-3" strokeWidth={1.75} />
                    Buy-Only
                  </span>
                </div>
              </>
            )}
          </CardContent>
        </Card>
      </section>

      {/* Primary Visual: Cumulative Equity Curve */}
      <Card>
        <CardHeader className="flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle>Cumulative Equity Curve</CardTitle>
            <CardDescription>
              Realized settled PnL trajectory across Polymarket binary windows (BJ time)
            </CardDescription>
          </div>
          <Tabs
            value={mode}
            onValueChange={(v) => setMode(v as ModeFilter)}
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
        </CardHeader>
        <CardContent>
          {loading || !data ? (
            <Skeleton className="h-[280px] w-full rounded-lg" />
          ) : (
            <EquityCurveChart
              data={data.equity_curve}
              height={280}
              accent={mode === "PAPER" ? "cyan" : undefined}
            />
          )}
        </CardContent>
      </Card>

      {/* Strategy Fleet Matrix */}
      <Card>
        <CardHeader className="flex-row items-center justify-between">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-primary" strokeWidth={1.75} />
              Strategy Fleet Matrix
            </CardTitle>
            <CardDescription>
              Click any strategy row to open full telemetry, fills &amp; parameter manifest
            </CardDescription>
          </div>
          <Link
            href="/strategies"
            className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline cursor-pointer"
          >
            Inspect all
            <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.75} />
          </Link>
        </CardHeader>
        <CardContent className="px-0 pb-2">
          {loading || !data ? (
            <div className="space-y-2 px-5 pb-4">
              {Array.from({ length: 5 }).map((_, i) => (
                <Skeleton key={i} className="h-9 w-full" />
              ))}
            </div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>Strategy</TableHead>
                  <TableHead>Market</TableHead>
                  <TableHead>Mode</TableHead>
                  <TableHead>Feed</TableHead>
                  <TableHead>Risk Tier</TableHead>
                  <TableHead className="w-[170px]">Dynamic Alloc</TableHead>
                  <TableHead className="text-right">W / L</TableHead>
                  <TableHead className="text-right">Net PnL</TableHead>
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

      {/* Bottom Split Row: Recent Settled Windows + Live Open Checkpoints */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        {/* Recent Settled Windows */}
        <Card>
          <CardHeader className="flex-row items-center justify-between">
            <div>
              <CardTitle>Recent Settled Windows</CardTitle>
              <CardDescription>
                Latest resolved binary outcomes and net realized PnL
              </CardDescription>
            </div>
            <Link
              href="/trades"
              className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline cursor-pointer"
            >
              Full ledger
              <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.75} />
            </Link>
          </CardHeader>
          <CardContent className="px-0 pb-2">
            {loading || !data ? (
              <div className="space-y-2 px-5 pb-4">
                {Array.from({ length: 4 }).map((_, i) => (
                  <Skeleton key={i} className="h-8 w-full" />
                ))}
              </div>
            ) : data.recent_windows.length === 0 ? (
              <div className="px-5 py-8 text-center font-mono text-xs text-muted-foreground">
                No settled windows for {mode} filter
              </div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>Time (BJ)</TableHead>
                    <TableHead>Strategy</TableHead>
                    <TableHead>Winner</TableHead>
                    <TableHead className="text-right">Cost</TableHead>
                    <TableHead className="text-right">Net PnL</TableHead>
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
          </CardContent>
        </Card>

        {/* Live Open Checkpoints */}
        <Card>
          <CardHeader className="flex-row items-center justify-between">
            <div>
              <CardTitle>Live Open Checkpoints</CardTitle>
              <CardDescription>
                In-flight binary inventory, merged pairs &amp; pending relayer redemptions
              </CardDescription>
            </div>
            <Badge variant="cyan" className="font-mono text-[10px]">
              {data ? `${data.open_checkpoints.length} ACTIVE` : "—"}
            </Badge>
          </CardHeader>
          <CardContent className="px-0 pb-2">
            {loading || !data ? (
              <div className="space-y-2 px-5 pb-4">
                {Array.from({ length: 3 }).map((_, i) => (
                  <Skeleton key={i} className="h-10 w-full" />
                ))}
              </div>
            ) : data.open_checkpoints.length === 0 ? (
              <div className="px-5 py-8 text-center font-mono text-xs text-muted-foreground">
                No active in-flight inventory checkpoints
              </div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>Strategy</TableHead>
                    <TableHead className="text-right">UP / DN Sh</TableHead>
                    <TableHead className="text-right">Merged</TableHead>
                    <TableHead className="text-right">VWAP (U/D)</TableHead>
                    <TableHead className="text-right">Pending Redeem</TableHead>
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
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
