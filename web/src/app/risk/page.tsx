"use client";

import * as React from "react";
import {
  ArrowDownCircle,
  ArrowRight,
  ArrowUpCircle,
  Clock,
  PieChart,
  ShieldAlert,
  Wallet,
} from "lucide-react";
import { toast } from "sonner";
import { demoteStrategy, fetchRisk, promoteStrategy } from "@/lib/api";
import type { RiskDecision, RiskResponse } from "@/lib/types";
import {
  formatInt,
  formatPct,
  formatUsd,
  pnlColorClass,
} from "@/lib/format";
import { useTerminal } from "@/components/providers";
import { AllocationBarChart } from "@/components/charts/allocation-bar-chart";
import { ModeBadge, RiskTierBadge } from "@/components/shared/telemetry-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

interface PendingAction {
  type: "demote" | "promote";
  decision: RiskDecision;
}

export default function RiskPage() {
  const { refreshTick, setDataSource, setIsRefreshing, markUpdated } =
    useTerminal();

  const [data, setData] = React.useState<RiskResponse | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [pendingAction, setPendingAction] =
    React.useState<PendingAction | null>(null);
  const [reason, setReason] = React.useState("");
  const [submitting, setSubmitting] = React.useState(false);

  const loadRisk = React.useCallback(async () => {
    setIsRefreshing(true);
    try {
      const res = await fetchRisk();
      setData(res);
      setDataSource(res.data_source);
      markUpdated();
    } finally {
      setLoading(false);
      setIsRefreshing(false);
    }
  }, [setDataSource, setIsRefreshing, markUpdated]);

  React.useEffect(() => {
    loadRisk();
  }, [loadRisk, refreshTick]);

  const handleConfirmAction = async () => {
    if (!pendingAction) return;
    setSubmitting(true);
    try {
      const { type, decision } = pendingAction;
      const res =
        type === "demote"
          ? await demoteStrategy(decision.strategy_id, reason.trim() || undefined)
          : await promoteStrategy(decision.strategy_id, reason.trim() || undefined);

      if (res.ok) {
        toast.success(
          type === "demote" ? "Strategy Demoted to Paper" : "Strategy Promoted to Probation",
          {
            description: `${decision.label || decision.strategy_id} → ${res.new_tier}. ${res.message}`,
          }
        );
        setPendingAction(null);
        setReason("");
        await loadRisk();
      } else {
        toast.error("Risk action failed", { description: res.message });
      }
    } catch (err) {
      toast.error("Risk action error", {
        description: err instanceof Error ? err.message : "Unknown error",
      });
    } finally {
      setSubmitting(false);
    }
  };

  const rebalanceLabel =
    data?.config?.rebalance_schedule ||
    (data?.config?.rebalance_interval_min
      ? `Every ${data.config.rebalance_interval_min}m`
      : "Every 15m");

  return (
    <div className="space-y-5">
      {/* Header Summary Bar */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] uppercase tracking-wider">
              Wallet Equity (USDC)
            </CardDescription>
            <Wallet className="h-4 w-4 text-primary" strokeWidth={1.75} />
          </CardHeader>
          <CardContent>
            {loading || !data ? (
              <Skeleton className="h-7 w-28" />
            ) : (
              <div className="font-mono text-2xl font-semibold tabular-nums text-foreground">
                {formatUsd(data.wallet_equity_usdc)}
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] uppercase tracking-wider">
              Total Allocated
            </CardDescription>
            <PieChart className="h-4 w-4 text-primary" strokeWidth={1.75} />
          </CardHeader>
          <CardContent>
            {loading || !data ? (
              <Skeleton className="h-7 w-24" />
            ) : (
              <div className="font-mono text-2xl font-semibold tabular-nums text-cyan-700 dark:text-cyan-300">
                {formatPct(data.total_allocated_pct)}
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] uppercase tracking-wider">
              Idle Cash Reserve
            </CardDescription>
            <ShieldAlert className="h-4 w-4 text-emerald-500" strokeWidth={1.75} />
          </CardHeader>
          <CardContent>
            {loading || !data ? (
              <Skeleton className="h-7 w-24" />
            ) : (
              <div className="font-mono text-2xl font-semibold tabular-nums text-emerald-700 dark:text-emerald-400">
                {formatPct(data.idle_cash_pct)}
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] uppercase tracking-wider">
              Rebalance Cadence
            </CardDescription>
            <Clock className="h-4 w-4 text-primary" strokeWidth={1.75} />
          </CardHeader>
          <CardContent>
            {loading || !data ? (
              <Skeleton className="h-7 w-32" />
            ) : (
              <div className="font-mono text-lg font-semibold text-foreground">
                {rebalanceLabel}
              </div>
            )}
          </CardContent>
        </Card>
      </section>

      {/* Capital Allocation Comparison Chart */}
      <Card>
        <CardHeader>
          <CardTitle>Capital Allocation: Base vs. Dynamic Weight</CardTitle>
          <CardDescription>
            Adaptive Kelly weight shifts across live strategy sleeves and unallocated USDC reserve
          </CardDescription>
        </CardHeader>
        <CardContent>
          {loading || !data ? (
            <Skeleton className="h-[240px] w-full rounded-lg" />
          ) : (
            <AllocationBarChart
              decisions={data.decisions}
              idleCashPct={data.idle_cash_pct}
            />
          )}
        </CardContent>
      </Card>

      {/* Portfolio Risk Matrix Table */}
      <Card>
        <CardHeader>
          <CardTitle>Portfolio Risk Matrix</CardTitle>
          <CardDescription>
            Tier classifications, dynamic sizing multipliers, and operator demote / promote overrides
          </CardDescription>
        </CardHeader>
        <CardContent className="px-0 pb-2">
          {loading || !data ? (
            <div className="space-y-2 px-5 pb-4">
              {Array.from({ length: 6 }).map((_, i) => (
                <Skeleton key={i} className="h-11 w-full" />
              ))}
            </div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>Strategy</TableHead>
                  <TableHead>Tier</TableHead>
                  <TableHead className="text-right">W / L</TableHead>
                  <TableHead className="text-right">Net PnL / ROI</TableHead>
                  <TableHead className="text-right">Rolling / DD</TableHead>
                  <TableHead className="text-right">Base → Dyn %</TableHead>
                  <TableHead className="text-right">Pool $</TableHead>
                  <TableHead>Bet Mode</TableHead>
                  <TableHead className="max-w-[220px]">Reason</TableHead>
                  <TableHead className="text-right">Action</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.decisions.map((d) => {
                  const isLive = d.mode.toUpperCase() === "LIVE";
                  const isDemoted = d.tier.toUpperCase() === "DEMOTED_PAPER";
                  const showDemote =
                    d.can_demote !== undefined
                      ? d.can_demote
                      : isLive && !isDemoted;
                  const showPromote =
                    d.can_promote !== undefined ? d.can_promote : isDemoted;

                  return (
                    <TableRow key={d.strategy_id}>
                      <TableCell>
                        <div className="flex items-center gap-1.5">
                          <span className="font-medium text-foreground whitespace-nowrap">
                            {d.label || d.strategy_id}
                          </span>
                          <ModeBadge mode={d.mode} />
                        </div>
                        <div className="font-mono text-[10px] text-muted-foreground">
                          {d.strategy_id}
                        </div>
                      </TableCell>
                      <TableCell>
                        <RiskTierBadge tier={d.tier} />
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground whitespace-nowrap">
                        {formatInt(d.wins)}/{formatInt(d.losses)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums whitespace-nowrap">
                        <div className={`font-semibold ${pnlColorClass(d.net_pnl)}`}>
                          {formatUsd(d.net_pnl, { signed: true })}
                        </div>
                        <div className="text-[10px] text-muted-foreground">
                          {formatPct(d.roi_pct, { signed: true })}
                        </div>
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums whitespace-nowrap">
                        <div className={pnlColorClass(d.rolling_pnl)}>
                          {formatUsd(d.rolling_pnl, { signed: true })}
                        </div>
                        <div className="text-[10px] text-rose-600 dark:text-rose-400">
                          DD {formatUsd(d.drawdown)}
                        </div>
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums whitespace-nowrap">
                        <span className="text-muted-foreground">
                          {formatPct(d.base_weight_pct)}
                        </span>
                        <span className="mx-1 text-muted-foreground">→</span>
                        <span className="font-semibold text-foreground">
                          {formatPct(d.dynamic_weight_pct)}
                        </span>
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-foreground whitespace-nowrap">
                        {formatUsd(d.pool_usdc, { decimals: 0 })}
                      </TableCell>
                      <TableCell>
                        <Badge variant="outline" className="font-mono text-[10px]">
                          {d.bet_mode}
                        </Badge>
                      </TableCell>
                      <TableCell className="max-w-[220px] truncate text-[11px] text-muted-foreground">
                        {d.reason}
                      </TableCell>
                      <TableCell className="text-right whitespace-nowrap">
                        {showDemote ? (
                          <Button
                            variant="destructive"
                            size="sm"
                            onClick={() => {
                              setReason("");
                              setPendingAction({ type: "demote", decision: d });
                            }}
                          >
                            <ArrowDownCircle className="h-3.5 w-3.5" strokeWidth={1.75} />
                            Demote to Paper
                          </Button>
                        ) : showPromote ? (
                          <Button
                            variant="success"
                            size="sm"
                            onClick={() => {
                              setReason("");
                              setPendingAction({ type: "promote", decision: d });
                            }}
                          >
                            <ArrowUpCircle className="h-3.5 w-3.5" strokeWidth={1.75} />
                            Promote to Probation
                          </Button>
                        ) : (
                          <span className="font-mono text-[11px] text-muted-foreground">
                            Shadow Only
                          </span>
                        )}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      {/* Risk Tier Audit Log */}
      <Card>
        <CardHeader>
          <CardTitle>Risk Tier Audit Log</CardTitle>
          <CardDescription>
            Chronological history of automatic and operator-initiated risk tier transitions
          </CardDescription>
        </CardHeader>
        <CardContent className="px-0 pb-2">
          {loading || !data ? (
            <div className="space-y-2 px-5 pb-4">
              {Array.from({ length: 4 }).map((_, i) => (
                <Skeleton key={i} className="h-9 w-full" />
              ))}
            </div>
          ) : data.events.length === 0 ? (
            <div className="px-5 py-8 text-center font-mono text-xs text-muted-foreground">
              No risk tier transitions recorded yet
            </div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>Time (BJ)</TableHead>
                  <TableHead>Strategy</TableHead>
                  <TableHead>Transition</TableHead>
                  <TableHead className="text-right">Dyn %</TableHead>
                  <TableHead>Reason</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.events.map((ev, i) => (
                  <TableRow key={ev.event_id ?? `${ev.strategy_id}-${i}`}>
                    <TableCell className="font-mono text-[11px] tabular-nums text-muted-foreground whitespace-nowrap">
                      {ev.ts_bj}
                    </TableCell>
                    <TableCell className="font-medium text-foreground whitespace-nowrap">
                      {ev.strategy_label || ev.strategy_id}
                    </TableCell>
                    <TableCell>
                      <div className="inline-flex items-center gap-1.5">
                        <RiskTierBadge tier={ev.prev_tier} />
                        <ArrowRight
                          className="h-3 w-3 text-muted-foreground"
                          strokeWidth={1.75}
                        />
                        <RiskTierBadge tier={ev.new_tier} />
                      </div>
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-foreground">
                      {formatPct(ev.dynamic_weight_pct)}
                    </TableCell>
                    <TableCell className="text-xs text-muted-foreground">
                      {ev.reason}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      {/* Confirmation Dialog for Demote / Promote */}
      <Dialog
        open={Boolean(pendingAction)}
        onOpenChange={(open) => {
          if (!open && !submitting) setPendingAction(null);
        }}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>
              {pendingAction?.type === "demote"
                ? "Demote Strategy to Paper Mode"
                : "Promote Strategy to Probation"}
            </DialogTitle>
            <DialogDescription>
              {pendingAction?.type === "demote"
                ? `Immediately sets ${pendingAction.decision.label || pendingAction.decision.strategy_id} dynamic weight to 0.0% and routes execution to paper-only simulation.`
                : `Re-enables ${pendingAction?.decision.label || pendingAction?.decision.strategy_id} under WARMUP probation floor sizing on live Polymarket orderbooks.`}
            </DialogDescription>
          </DialogHeader>

          <div className="mt-4 space-y-1.5">
            <label
              htmlFor="risk-action-reason"
              className="text-[11px] font-medium text-muted-foreground"
            >
              Operator Audit Note (optional)
            </label>
            <Input
              id="risk-action-reason"
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder={
                pendingAction?.type === "demote"
                  ? "e.g. Spread regime shift / manual drawdown pause"
                  : "e.g. Paper validation recovered above threshold"
              }
            />
          </div>

          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setPendingAction(null)}
              disabled={submitting}
            >
              Cancel
            </Button>
            <Button
              variant={
                pendingAction?.type === "demote" ? "destructive" : "success"
              }
              onClick={handleConfirmAction}
              disabled={submitting}
            >
              {submitting
                ? "Applying…"
                : pendingAction?.type === "demote"
                  ? "Confirm Demote"
                  : "Confirm Promote"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
