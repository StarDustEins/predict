"use client";

import * as React from "react";
import { fetchStrategyDetail } from "@/lib/api";
import type { StrategyDetailResponse, StrategySummary } from "@/lib/types";
import {
  formatInt,
  formatPct,
  formatPrice,
  formatShares,
  formatShortId,
  formatUsd,
  pnlColorClass,
} from "@/lib/format";
import { EquityCurveChart } from "@/components/charts/equity-curve-chart";
import {
  FeedBadge,
  LiquidityBadge,
  ModeBadge,
  OutcomeBadge,
  RiskTierBadge,
} from "@/components/shared/telemetry-badges";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

interface StrategyInspectorSheetProps {
  strategyId: string | null;
  fallbackSummary?: StrategySummary | null;
  onClose: () => void;
}

export function StrategyInspectorSheet({
  strategyId,
  fallbackSummary,
  onClose,
}: StrategyInspectorSheetProps) {
  const [detail, setDetail] = React.useState<StrategyDetailResponse | null>(
    null
  );
  const [loading, setLoading] = React.useState(false);

  React.useEffect(() => {
    if (!strategyId) {
      setDetail(null);
      return;
    }
    let active = true;
    setLoading(true);
    fetchStrategyDetail(strategyId)
      .then((res) => {
        if (!active) return;
        setDetail(res);
      })
      .finally(() => {
        if (!active) return;
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [strategyId]);

  const s = detail?.strategy ?? fallbackSummary ?? null;
  const paramEntries = detail?.params ? Object.entries(detail.params) : [];

  return (
    <Sheet open={Boolean(strategyId)} onOpenChange={(open) => !open && onClose()}>
      <SheetContent side="right" className="p-0 flex flex-col">
        <SheetHeader>
          <div className="flex flex-wrap items-center gap-2">
            <SheetTitle>{s?.label || strategyId || "Strategy"}</SheetTitle>
            {s && <ModeBadge mode={s.mode} />}
            {s && <RiskTierBadge tier={s.risk_tier} />}
            {s && <FeedBadge strategy={s} />}
          </div>
          <SheetDescription className="font-mono text-[11px]">
            {s
              ? `${s.strategy_id} · ${s.strategy_class} · ${s.market || `${s.symbol} ${s.timeframe}`}`
              : "Loading strategy telemetry…"}
          </SheetDescription>
        </SheetHeader>

        <ScrollArea className="flex-1">
          <div className="space-y-5 p-5">
            {/* Mini Equity Curve */}
            <div>
              <div className="mb-2 flex items-center justify-between">
                <span className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                  Strategy Equity Curve
                </span>
                {s && (
                  <span
                    className={`font-mono text-xs font-semibold tabular-nums ${pnlColorClass(s.net_pnl)}`}
                  >
                    {formatUsd(s.net_pnl, { signed: true })}
                  </span>
                )}
              </div>
              {loading || !detail ? (
                <Skeleton className="h-[168px] w-full rounded-lg" />
              ) : (
                <div className="rounded-xl border border-border bg-secondary/25 p-2.5">
                  <EquityCurveChart
                    data={detail.equity_curve}
                    height={160}
                    compact
                  />
                </div>
              )}
            </div>

            {/* Key Metrics Grid */}
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
              {[
                {
                  label: "Win Rate",
                  value: s ? formatPct(s.win_rate_pct) : "—",
                  sub: s ? `${formatInt(s.wins)}W / ${formatInt(s.losses)}L` : "",
                },
                {
                  label: "Total ROI",
                  value: s ? formatPct(s.roi_pct, { signed: true }) : "—",
                  valueClass: s ? pnlColorClass(s.roi_pct) : "",
                  sub: s ? `Pool ${formatUsd(s.pool_usdc, { decimals: 0 })}` : "",
                },
                {
                  label: "Rolling ROI",
                  value: s
                    ? formatPct(s.rolling_roi_pct ?? 0, { signed: true })
                    : "—",
                  valueClass: s ? pnlColorClass(s.rolling_roi_pct ?? 0) : "",
                  sub: s
                    ? formatUsd(s.rolling_pnl ?? 0, { signed: true })
                    : "",
                },
                {
                  label: "Drawdown",
                  value: s ? formatUsd(s.drawdown ?? 0) : "—",
                  valueClass:
                    (s?.drawdown ?? 0) < 0
                      ? "text-rose-600 dark:text-rose-400"
                      : "",
                  sub: s?.max_drawdown
                    ? `Max ${formatUsd(s.max_drawdown)}`
                    : "Current",
                },
                {
                  label: "Consec. Losses",
                  value: s ? formatInt(s.consecutive_losses ?? 0) : "—",
                  sub: s?.bet_mode || "Active sizing",
                },
                {
                  label: "Merged Shares",
                  value: s ? formatShares(s.merged_shares ?? 0, 1) : "—",
                  valueClass: "text-cyan-700 dark:text-cyan-300",
                  sub:
                    s?.maker_ratio_pct !== undefined
                      ? `Maker ${formatPct(s.maker_ratio_pct)}`
                      : "Relayer recycled",
                },
              ].map((m) => (
                <div
                  key={m.label}
                  className="rounded-lg border border-border/80 bg-secondary/35 px-3 py-2.5"
                >
                  <div className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
                    {m.label}
                  </div>
                  <div
                    className={`mt-1 font-mono text-sm font-semibold tabular-nums text-foreground ${m.valueClass ?? ""}`}
                  >
                    {m.value}
                  </div>
                  {m.sub && (
                    <div className="mt-0.5 truncate font-mono text-[10px] text-muted-foreground">
                      {m.sub}
                    </div>
                  )}
                </div>
              ))}
            </div>

            {/* Sub-Tabs: Recent Windows, Recent Fills, Config Parameters */}
            <Tabs defaultValue="windows">
              <TabsList className="w-full justify-start">
                <TabsTrigger value="windows">
                  Recent Windows ({detail?.recent_windows.length ?? 0})
                </TabsTrigger>
                <TabsTrigger value="fills">
                  Recent Fills ({detail?.recent_fills.length ?? 0})
                </TabsTrigger>
                <TabsTrigger value="params">
                  Config Parameters ({paramEntries.length})
                </TabsTrigger>
              </TabsList>

              <TabsContent value="windows">
                {loading ? (
                  <Skeleton className="h-32 w-full" />
                ) : !detail || detail.recent_windows.length === 0 ? (
                  <div className="rounded-lg border border-dashed border-border py-8 text-center font-mono text-xs text-muted-foreground">
                    No recent settled windows for this strategy
                  </div>
                ) : (
                  <div className="rounded-xl border border-border overflow-hidden">
                    <Table>
                      <TableHeader>
                        <TableRow className="hover:bg-transparent">
                          <TableHead>Time (BJ)</TableHead>
                          <TableHead>Winner</TableHead>
                          <TableHead className="text-right">Cost</TableHead>
                          <TableHead className="text-right">Net PnL</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {detail.recent_windows.map((w, i) => (
                          <TableRow key={w.window_id ?? i}>
                            <TableCell className="font-mono text-[11px] tabular-nums text-muted-foreground">
                              {w.ts_bj}
                            </TableCell>
                            <TableCell>
                              <OutcomeBadge outcome={w.winner} />
                            </TableCell>
                            <TableCell className="text-right font-mono text-xs tabular-nums">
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
                  </div>
                )}
              </TabsContent>

              <TabsContent value="fills">
                {loading ? (
                  <Skeleton className="h-32 w-full" />
                ) : !detail || detail.recent_fills.length === 0 ? (
                  <div className="rounded-lg border border-dashed border-border py-8 text-center font-mono text-xs text-muted-foreground">
                    No recent execution fills for this strategy
                  </div>
                ) : (
                  <div className="rounded-xl border border-border overflow-hidden">
                    <Table>
                      <TableHeader>
                        <TableRow className="hover:bg-transparent">
                          <TableHead>Time (BJ)</TableHead>
                          <TableHead>Side / Out</TableHead>
                          <TableHead>Liq</TableHead>
                          <TableHead className="text-right">Price</TableHead>
                          <TableHead className="text-right">Shares</TableHead>
                          <TableHead className="text-right">Notional</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {detail.recent_fills.map((f, i) => (
                          <TableRow key={f.fill_id ?? `${f.order_id}-${i}`}>
                            <TableCell className="font-mono text-[11px] tabular-nums text-muted-foreground">
                              <div>{f.ts_bj}</div>
                              <div className="text-[10px]">
                                {formatShortId(f.order_id, 6, 4)}
                              </div>
                            </TableCell>
                            <TableCell>
                              <div className="flex items-center gap-1">
                                <Badge variant="emerald" className="font-mono text-[10px]">
                                  {f.side || "BUY"}
                                </Badge>
                                <OutcomeBadge outcome={f.outcome} />
                              </div>
                            </TableCell>
                            <TableCell>
                              <LiquidityBadge liquidity={f.liquidity} />
                            </TableCell>
                            <TableCell className="text-right font-mono text-xs tabular-nums">
                              {formatPrice(f.price)}
                            </TableCell>
                            <TableCell className="text-right font-mono text-xs tabular-nums">
                              {formatShares(f.shares, 1)}
                            </TableCell>
                            <TableCell className="text-right font-mono text-xs tabular-nums">
                              {formatUsd(f.notional_usdc)}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                )}
              </TabsContent>

              <TabsContent value="params">
                {loading ? (
                  <Skeleton className="h-32 w-full" />
                ) : paramEntries.length === 0 ? (
                  <div className="rounded-lg border border-dashed border-border py-8 text-center font-mono text-xs text-muted-foreground">
                    No configuration parameters returned
                  </div>
                ) : (
                  <div className="rounded-xl border border-border overflow-hidden">
                    <Table>
                      <TableHeader>
                        <TableRow className="hover:bg-transparent">
                          <TableHead>Parameter</TableHead>
                          <TableHead className="text-right">Value</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {paramEntries.map(([key, val]) => (
                          <TableRow key={key}>
                            <TableCell className="font-mono text-xs text-muted-foreground">
                              {key}
                            </TableCell>
                            <TableCell className="text-right font-mono text-xs font-medium text-foreground">
                              {typeof val === "object" && val !== null
                                ? JSON.stringify(val)
                                : String(val)}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                )}
              </TabsContent>
            </Tabs>
          </div>
        </ScrollArea>
      </SheetContent>
    </Sheet>
  );
}
