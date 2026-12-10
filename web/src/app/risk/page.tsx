"use client";

import * as React from "react";
import {
  ArrowDownCircle,
  ArrowRight,
  ArrowUpCircle,
  CalendarClock,
  Clock,
  Landmark,
  PieChart,
  ShieldAlert,
  Wallet,
} from "lucide-react";
import { toast } from "sonner";
import { demoteStrategy, describeApiError, fetchRisk, promoteStrategy } from "@/lib/api";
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

interface PendingAction {
  type: "demote" | "promote";
  decision: RiskDecision;
}

function formatUtcShort(utc: string | null): string {
  if (!utc) return "";
  const dt = new Date(utc);
  if (Number.isNaN(dt.getTime())) return utc;
  const bj = new Date(dt.getTime() + 8 * 3600 * 1000);
  const pad = (v: number) => String(v).padStart(2, "0");
  return `${pad(bj.getUTCMonth() + 1)}-${pad(bj.getUTCDate())} ${pad(bj.getUTCHours())}:${pad(bj.getUTCMinutes())} BJ`;
}

function ManualOverrideBadge({ override }: { override: string | null }) {
  if (!override) return null;
  const upper = override.toUpperCase();
  if (upper === "FORCE_PAPER") {
    return (
      <Badge variant="rose" className="font-mono text-[10px]">
        FORCE_PAPER
      </Badge>
    );
  }
  if (upper === "PROBATION") {
    return (
      <Badge variant="amber" className="font-mono text-[10px]">
        PROBATION
      </Badge>
    );
  }
  return (
    <Badge variant="muted" className="font-mono text-[10px]">
      {upper}
    </Badge>
  );
}

function perfScoreClass(score: number | null): string {
  if (score === null) return "text-muted-foreground";
  if (score > 0.0001) return "text-emerald-600 dark:text-emerald-400";
  if (score < -0.0001) return "text-rose-600 dark:text-rose-400";
  return "text-muted-foreground";
}

export default function RiskPage() {
  const { refreshTick, setDataSource, setIsRefreshing, markUpdated, dataSource } =
    useTerminal();
  const isOffline = dataSource === "offline";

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
          type === "demote" ? "策略已降级为纸盘" : "策略已提升为观察期",
          {
            description: `${decision.label || decision.strategy_id} → ${res.new_tier}。${res.message}`,
          }
        );
        setPendingAction(null);
        setReason("");
        await loadRisk();
      } else {
        toast.error(
          type === "demote" ? "降级被 API 拒绝" : "提升被 API 拒绝",
          { description: res.message || "后端返回 ok=false，未应用任何变更。" }
        );
      }
    } catch (err) {
      toast.error(
        pendingAction.type === "demote"
          ? "降级失败 · 未应用任何变更"
          : "提升失败 · 未应用任何变更",
        { description: describeApiError(err) }
      );
    } finally {
      setSubmitting(false);
    }
  };

  const rebalanceLabel =
    data?.config?.rebalance_schedule ||
    (data?.config?.rebalance_interval_min
      ? `每 ${data.config.rebalance_interval_min} 分钟`
      : "每 15 分钟");

  const reserveFloorPct = data?.cash_reserve_pct ?? null;
  const reserveFloorUsdc =
    data && reserveFloorPct !== null && data.wallet_equity_usdc !== null
      ? (data.wallet_equity_usdc * reserveFloorPct) / 100
      : null;
  const reserveBreached =
    data !== null &&
    reserveFloorPct !== null &&
    data.idle_cash_pct + 0.05 < reserveFloorPct;
  const ratchet = data?.upgrades_only_at_daily_maintenance ?? null;

  return (
    <div className="space-y-5">
      {/* Header Summary Bar */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] uppercase tracking-wider">
              钱包总权益（USDC）
            </CardDescription>
            <Wallet className="h-4 w-4 text-primary" strokeWidth={1.75} />
          </CardHeader>
          <CardContent>
            {loading || !data ? (
              <Skeleton className="h-7 w-28" />
            ) : (
              <div className="font-mono text-2xl font-semibold tabular-nums text-foreground">
                {data.wallet_equity_usdc !== null
                  ? formatUsd(data.wallet_equity_usdc)
                  : "—"}
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] uppercase tracking-wider">
              已分配总占比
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
              闲置现金储备
            </CardDescription>
            <ShieldAlert className="h-4 w-4 text-emerald-500" strokeWidth={1.75} />
          </CardHeader>
          <CardContent>
            {loading || !data ? (
              <Skeleton className="h-7 w-24" />
            ) : (
              <>
                <div className="font-mono text-2xl font-semibold tabular-nums text-emerald-700 dark:text-emerald-400">
                  {data.idle_cash_usdc !== null
                    ? formatUsd(data.idle_cash_usdc)
                    : formatPct(data.idle_cash_pct)}
                </div>
                <div className="mt-1 font-mono text-[11px] tabular-nums text-muted-foreground">
                  {data.idle_cash_usdc !== null
                    ? `占权益 ${formatPct(data.idle_cash_pct)} 闲置`
                    : "占权益闲置 · 钱包总权益未知"}
                </div>
              </>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardDescription className="text-[11px] uppercase tracking-wider">
              再平衡节奏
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

      {/* Capital Preservation Policy */}
      <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader className="flex-row items-start justify-between space-y-0 pb-2">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Landmark className="h-4 w-4 text-primary" strokeWidth={1.75} />
                现金储备底线
              </CardTitle>
              <CardDescription>
                钱包权益中永久保留、永不分配给实盘策略池的缓冲资金
              </CardDescription>
            </div>
            {data && reserveFloorPct !== null && (
              <Badge
                variant={reserveBreached ? "rose" : "emerald"}
                className="shrink-0 font-mono text-[10px]"
              >
                {reserveBreached ? "低于底线" : "底线以上"}
              </Badge>
            )}
          </CardHeader>
          <CardContent className="space-y-2.5 pt-1">
            {loading || !data ? (
              <Skeleton className="h-12 w-full" />
            ) : reserveFloorPct === null ? (
              <div className="font-mono text-xs text-muted-foreground">
                后端未上报现金储备底线
              </div>
            ) : (
              <>
                <div className="flex items-baseline justify-between gap-3 font-mono tabular-nums">
                  <span className="text-2xl font-semibold text-foreground">
                    {formatPct(reserveFloorPct, { decimals: 0 })}
                    <span className="ml-2 text-[11px] font-normal text-muted-foreground">
                      底线{reserveFloorUsdc !== null ? ` · ${formatUsd(reserveFloorUsdc, { decimals: 0 })}` : ""}
                    </span>
                  </span>
                  <span className="text-[11px] text-muted-foreground">
                    闲置 {formatPct(data.idle_cash_pct)}
                    {data.idle_cash_usdc !== null
                      ? ` · ${formatUsd(data.idle_cash_usdc, { decimals: 0 })}`
                      : ""}
                  </span>
                </div>
                <Progress
                  value={Math.min(100, Math.max(0, data.idle_cash_pct))}
                  indicatorClassName={reserveBreached ? "bg-rose-500" : "bg-emerald-500"}
                  aria-label="闲置资金相对储备底线"
                />
                <p className="font-mono text-[10px] text-muted-foreground">
                  可分配给实盘池的上限：权益的 {formatPct(Math.max(0, 100 - reserveFloorPct), { decimals: 0 })}
                </p>
              </>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex-row items-start justify-between space-y-0 pb-2">
            <div>
              <CardTitle className="flex items-center gap-2">
                <CalendarClock className="h-4 w-4 text-primary" strokeWidth={1.75} />
                升级棘轮
              </CardTitle>
              <CardDescription>
                非对称等级政策：降级与缩池永远立即生效
              </CardDescription>
            </div>
            {data && ratchet !== null && (
              <Badge
                variant={ratchet ? "cyan" : "amber"}
                className="shrink-0 font-mono text-[10px]"
              >
                {ratchet ? "每日 06:00 棘轮" : "日内即时"}
              </Badge>
            )}
          </CardHeader>
          <CardContent className="pt-1">
            {loading || !data ? (
              <Skeleton className="h-12 w-full" />
            ) : ratchet === null ? (
              <div className="font-mono text-xs text-muted-foreground">
                后端未上报升级策略
              </div>
            ) : (
              <div className="space-y-1.5">
                <div className="font-mono text-lg font-semibold text-foreground">
                  {ratchet ? "每日 06:00 棘轮" : "日内即时升级"}
                </div>
                <p className="text-[11px] leading-relaxed text-muted-foreground">
                  {ratchet
                    ? "等级提升与扩池仅在每日 06:00（UTC+8）维护窗口执行；日内再平衡只能削减风险。"
                    : "等级提升与扩池可在每次日内再平衡周期执行。"}
                </p>
              </div>
            )}
          </CardContent>
        </Card>
      </section>

      {/* Capital Allocation Comparison Chart */}
      <Card>
        <CardHeader>
          <CardTitle>资金分配：基础权重 vs 动态权重</CardTitle>
          <CardDescription>
            实盘策略 sleeve 的自适应 Kelly 权重迁移与未分配 USDC 储备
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
          <CardTitle>组合风险矩阵</CardTitle>
          <CardDescription>
            等级分类、动态仓位乘数与操作员降级 / 提升覆盖控制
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
                  <TableHead>策略</TableHead>
                  <TableHead>等级 / 覆盖</TableHead>
                  <TableHead className="text-right">绩效分</TableHead>
                  <TableHead className="text-right">胜 / 负</TableHead>
                  <TableHead className="text-right">净盈亏 / ROI</TableHead>
                  <TableHead className="text-right">近期 / 回撤</TableHead>
                  <TableHead className="text-right">基础 → 动态 %</TableHead>
                  <TableHead className="text-right">资金池 $</TableHead>
                  <TableHead>下注模式</TableHead>
                  <TableHead className="max-w-[220px]">原因</TableHead>
                  <TableHead className="text-right">操作</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.decisions.length === 0 && (
                  <TableRow className="hover:bg-transparent">
                    <TableCell
                      colSpan={11}
                      className="py-8 text-center font-mono text-xs text-muted-foreground"
                    >
                      没有处于风控管理下的实盘策略槽位
                    </TableCell>
                  </TableRow>
                )}
                {data.decisions.map((d) => {
                  // Strict: Demote only for non-demoted LIVE slots, Promote only for demoted ones.
                  const showDemote = d.can_demote;
                  const showPromote = d.can_promote;
                  const actionTitle = isOffline
                    ? "API 离线 · 风险操作已禁用"
                    : undefined;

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
                        <div className="flex flex-wrap items-center gap-1">
                          <RiskTierBadge tier={d.tier} />
                          <ManualOverrideBadge override={d.manual_override} />
                        </div>
                        {(d.demoted_at_utc || d.evaluation_epoch_utc) && (
                          <div className="mt-0.5 font-mono text-[10px] text-muted-foreground whitespace-nowrap">
                            {d.demoted_at_utc
                              ? `降级于 ${formatUtcShort(d.demoted_at_utc)}`
                              : `考核自 ${formatUtcShort(d.evaluation_epoch_utc)}`}
                          </div>
                        )}
                      </TableCell>
                      <TableCell
                        className={`text-right font-mono text-xs tabular-nums whitespace-nowrap ${perfScoreClass(d.perf_score)}`}
                      >
                        {d.perf_score !== null ? d.perf_score.toFixed(3) : "—"}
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
                          回撤 {formatUsd(d.drawdown)}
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
                            disabled={isOffline}
                            title={actionTitle}
                            onClick={() => {
                              setReason("");
                              setPendingAction({ type: "demote", decision: d });
                            }}
                          >
                            <ArrowDownCircle className="h-3.5 w-3.5" strokeWidth={1.75} />
                            降级为纸盘
                          </Button>
                        ) : showPromote ? (
                          <Button
                            variant="success"
                            size="sm"
                            disabled={isOffline}
                            title={actionTitle}
                            onClick={() => {
                              setReason("");
                              setPendingAction({ type: "promote", decision: d });
                            }}
                          >
                            <ArrowUpCircle className="h-3.5 w-3.5" strokeWidth={1.75} />
                            提升为观察期
                          </Button>
                        ) : (
                          <span className="font-mono text-[11px] text-muted-foreground">
                            仅影子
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
          <CardTitle>风险等级审计日志</CardTitle>
          <CardDescription>
            自动与操作员发起的风险等级迁移历史（按时间排序）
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
              尚未记录任何风险等级迁移
            </div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>时间（北京）</TableHead>
                  <TableHead>策略</TableHead>
                  <TableHead>迁移</TableHead>
                  <TableHead className="text-right">动态 %</TableHead>
                  <TableHead>原因</TableHead>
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
                ? "将策略降级为纸盘模式"
                : "将策略提升为观察期"}
            </DialogTitle>
            <DialogDescription>
              {pendingAction?.type === "demote"
                ? `立即将 ${pendingAction.decision.label || pendingAction.decision.strategy_id} 的动态权重设为 0.0%，并切换到仅纸盘模拟执行。`
                : `在实盘 Polymarket 订单簿上以 WARMUP 观察期底仓 sizing 重新启用 ${pendingAction?.decision.label || pendingAction?.decision.strategy_id}。`}
            </DialogDescription>
          </DialogHeader>

          <div className="mt-4 space-y-1.5">
            <label
              htmlFor="risk-action-reason"
              className="text-[11px] font-medium text-muted-foreground"
            >
              操作员审计备注（可选）
            </label>
            <Input
              id="risk-action-reason"
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder={
                pendingAction?.type === "demote"
                  ? "例如：价差环境变化 / 手动回撤暂停"
                  : "例如：纸盘验证已恢复至阈值以上"
              }
            />
          </div>

          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => setPendingAction(null)}
              disabled={submitting}
            >
              取消
            </Button>
            <Button
              variant={
                pendingAction?.type === "demote" ? "destructive" : "success"
              }
              onClick={handleConfirmAction}
              disabled={submitting || isOffline}
            >
              {submitting
                ? "应用中…"
                : pendingAction?.type === "demote"
                  ? "确认降级"
                  : "确认提升"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
