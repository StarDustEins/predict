"use client";

import * as React from "react";
import { toast } from "sonner";
import {
  demoteStrategy,
  describeApiError,
  fetchStrategyDetail,
  pauseStrategy,
  promoteStrategy,
  resumeStrategy,
  setStrategyQuota,
} from "@/lib/api";
import type {
  RiskActionResponse,
  StrategyDetailResponse,
  StrategySummary,
} from "@/lib/types";
import { useTerminal } from "@/components/providers";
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
import { readParticipation } from "@/components/strategies/strategy-board";
import {
  FeedBadge,
  LiquidityBadge,
  ModeBadge,
  OutcomeBadge,
  RiskTierBadge,
} from "@/components/shared/telemetry-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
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

type ControlAction = "pause" | "resume" | "demote" | "promote";

const CONTROL_COPY: Record<
  ControlAction,
  { title: string; description: string; confirm: string; variant: "secondary" | "success" | "destructive" }
> = {
  pause: {
    title: "暂停策略",
    description: "停止新的实盘建仓，已有持仓出场继续。",
    confirm: "确认暂停",
    variant: "secondary",
  },
  resume: {
    title: "恢复策略",
    description: "未降级时清除暂停，可以重新开仓。",
    confirm: "确认恢复",
    variant: "success",
  },
  demote: {
    title: "降为纸盘",
    description: "停止新的实盘建仓，已有持仓出场继续。",
    confirm: "确认降级",
    variant: "destructive",
  },
  promote: {
    title: "升为观察",
    description: "以观察仓试用额度重新允许实盘建仓。",
    confirm: "确认升级",
    variant: "success",
  },
};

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
  const { dataSource, refreshTick, triggerRefresh } = useTerminal();
  const [detail, setDetail] = React.useState<StrategyDetailResponse | null>(
    null
  );
  const [loading, setLoading] = React.useState(false);
  const [pending, setPending] = React.useState<ControlAction | null>(null);
  const [submitting, setSubmitting] = React.useState(false);
  const [notice, setNotice] = React.useState<string | null>(null);
  const [quotaInput, setQuotaInput] = React.useState("");

  React.useEffect(() => {
    setNotice(null);
    setPending(null);
    setDetail(null);
  }, [strategyId]);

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
  }, [strategyId, refreshTick]);

  React.useEffect(() => {
    const weight = detail?.strategy?.dynamic_weight_pct;
    if (weight == null || !Number.isFinite(weight)) return;
    setQuotaInput(String(Math.round(weight * 10) / 10));
  }, [detail?.strategy?.strategy_id, detail?.strategy?.dynamic_weight_pct]);

  const s = detail?.strategy ?? fallbackSummary ?? null;
  const participation = s ? readParticipation(s) : null;
  const paramEntries = detail?.params ? Object.entries(detail.params) : [];
  const liveMode = (s?.mode || "").toUpperCase() === "LIVE";
  const demoted =
    s?.risk_tier === "DEMOTED_PAPER" || s?.risk_tier === "ELIMINATED";
  const controlsOffline =
    dataSource === "offline" || detail?.data_source === "offline";
  const showControls = Boolean(detail && s);

  const applyControl = async (action: ControlAction) => {
    if (!s) return;
    setSubmitting(true);
    try {
      let res: RiskActionResponse;
      if (action === "pause") res = await pauseStrategy(s.strategy_id);
      else if (action === "resume") res = await resumeStrategy(s.strategy_id);
      else if (action === "demote") res = await demoteStrategy(s.strategy_id);
      else res = await promoteStrategy(s.strategy_id);
      setNotice(res.message);
      if (res.ok) {
        toast.success(res.message);
        setPending(null);
        triggerRefresh();
      } else {
        toast.error(res.message || "操作被拒绝");
      }
    } catch (err) {
      toast.error("操作失败，未应用任何变更", {
        description: describeApiError(err),
      });
    } finally {
      setSubmitting(false);
    }
  };

  const submitQuota = async (clear: boolean) => {
    if (!s) return;
    if (!clear) {
      const value = Number(quotaInput);
      if (!Number.isFinite(value) || value <= 0) {
        toast.error("请输入大于 0 的配额百分比");
        return;
      }
    }
    setSubmitting(true);
    try {
      const res = clear
        ? await setStrategyQuota(s.strategy_id, { clear: true })
        : await setStrategyQuota(s.strategy_id, Number(quotaInput));
      setNotice(res.message);
      if (res.ok) {
        toast.success(res.message);
        triggerRefresh();
      } else {
        toast.error(res.message || "配额未改");
      }
    } catch (err) {
      toast.error("配额没有写入", {
        description: describeApiError(err),
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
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
              : "正在加载策略遥测…"}
          </SheetDescription>
        </SheetHeader>

        <ScrollArea className="flex-1">
          <div className="space-y-5 p-5">
            {showControls && s && (
              <div className="rounded-xl border border-border bg-secondary/25 p-3">
                <div className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                  运行控制
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {s.paused
                    ? "当前已暂停，不再开新的实盘建仓。"
                    : "当前未暂停。"}
                </p>
                {notice && (
                  <p className="mt-1 text-xs text-foreground">{notice}</p>
                )}
                <div className="mt-3 flex flex-wrap gap-2">
                  {s.paused ? (
                    <Button
                      size="sm"
                      variant="success"
                      disabled={submitting || controlsOffline}
                      onClick={() => setPending("resume")}
                    >
                      恢复
                    </Button>
                  ) : (
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={submitting || controlsOffline}
                      onClick={() => setPending("pause")}
                    >
                      暂停
                    </Button>
                  )}
                  {liveMode && !demoted && (
                    <Button
                      size="sm"
                      variant="destructive"
                      disabled={submitting || controlsOffline}
                      onClick={() => setPending("demote")}
                    >
                      降为纸盘
                    </Button>
                  )}
                  {liveMode && demoted && (
                    <Button
                      size="sm"
                      variant="success"
                      disabled={submitting || controlsOffline}
                      onClick={() => setPending("promote")}
                    >
                      升为观察
                    </Button>
                  )}
                </div>
                {liveMode && !demoted && (
                  <div className="mt-3 flex flex-wrap items-center gap-2">
                    <Input
                      type="number"
                      inputMode="decimal"
                      min={1}
                      max={25}
                      step={0.1}
                      value={quotaInput}
                      disabled={submitting || controlsOffline}
                      aria-label="配额百分比"
                      className="w-24"
                      onChange={(event) => setQuotaInput(event.target.value)}
                    />
                    <Button
                      size="sm"
                      disabled={submitting || controlsOffline}
                      onClick={() => void submitQuota(false)}
                    >
                      设定配额
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={submitting || controlsOffline}
                      onClick={() => void submitQuota(true)}
                    >
                      恢复自动
                    </Button>
                  </div>
                )}
              </div>
            )}

            {/* Mini Equity Curve */}
            <div>
              <div className="mb-2 flex items-center justify-between">
                <span className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                  策略权益曲线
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
                  label: "出手率",
                  value:
                    participation?.pct == null
                      ? "—"
                      : formatPct(participation.pct, { decimals: 1 }),
                  sub:
                    participation && participation.settled > 0
                      ? `${formatInt(participation.traded)} / ${formatInt(participation.settled)} 窗`
                      : "尚无结算",
                },
                {
                  label: "胜率",
                  value: s ? formatPct(s.win_rate_pct) : "—",
                  sub: s
                    ? `${formatInt(s.wins)}W / ${formatInt(s.losses)}L${
                        s.participation_trades !== undefined &&
                        s.traded_windows !== s.participation_trades
                          ? " · 近期"
                          : ""
                      }`
                    : "",
                },
                {
                  label: "总 ROI",
                  value: s ? formatPct(s.roi_pct, { signed: true }) : "—",
                  valueClass: s ? pnlColorClass(s.roi_pct) : "",
                  sub: s ? `Pool ${formatUsd(s.pool_usdc, { decimals: 0 })}` : "",
                },
                {
                  label: "近期 ROI",
                  value: s
                    ? formatPct(s.rolling_roi_pct ?? 0, { signed: true })
                    : "—",
                  valueClass: s ? pnlColorClass(s.rolling_roi_pct ?? 0) : "",
                  sub: s
                    ? formatUsd(s.rolling_pnl ?? 0, { signed: true })
                    : "",
                },
                {
                  label: "回撤",
                  value: s ? formatUsd(s.drawdown ?? 0) : "—",
                  valueClass:
                    (s?.drawdown ?? 0) < 0
                      ? "text-rose-600 dark:text-rose-400"
                      : "",
                  sub: s?.max_drawdown
                    ? `最大 ${formatUsd(s.max_drawdown)}`
                    : "当前",
                },
                {
                  label: "连续亏损",
                  value: s ? formatInt(s.consecutive_losses ?? 0) : "—",
                  sub: s?.bet_mode || "主动 sizing",
                },
                {
                  label: "合并份额",
                  value: s ? formatShares(s.merged_shares ?? 0, 1) : "—",
                  valueClass: "text-cyan-700 dark:text-cyan-300",
                  sub:
                    s?.maker_ratio_pct !== undefined
                      ? `Maker ${formatPct(s.maker_ratio_pct)}`
                      : "中继已回收",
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
                  近期窗口（{detail?.recent_windows.length ?? 0}）
                </TabsTrigger>
                <TabsTrigger value="fills">
                  近期成交（{detail?.recent_fills.length ?? 0}）
                </TabsTrigger>
                <TabsTrigger value="params">
                  配置参数（{paramEntries.length}）
                </TabsTrigger>
              </TabsList>

              <TabsContent value="windows">
                {loading ? (
                  <Skeleton className="h-32 w-full" />
                ) : !detail || detail.recent_windows.length === 0 ? (
                  <div className="rounded-lg border border-dashed border-border py-8 text-center font-mono text-xs text-muted-foreground">
                    该策略暂无近期已结算窗口
                  </div>
                ) : (
                  <div className="rounded-xl border border-border overflow-hidden">
                    <Table>
                      <TableHeader>
                        <TableRow className="hover:bg-transparent">
                          <TableHead>时间（北京）</TableHead>
                          <TableHead>赢家</TableHead>
                          <TableHead className="text-right">成本</TableHead>
                          <TableHead className="text-right">净盈亏</TableHead>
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
                    该策略暂无近期成交
                  </div>
                ) : (
                  <div className="rounded-xl border border-border overflow-hidden">
                    <Table>
                      <TableHeader>
                        <TableRow className="hover:bg-transparent">
                          <TableHead>时间（北京）</TableHead>
                          <TableHead>方向 / 结果</TableHead>
                          <TableHead>流动性</TableHead>
                          <TableHead className="text-right">价格</TableHead>
                          <TableHead className="text-right">份额</TableHead>
                          <TableHead className="text-right">名义金额</TableHead>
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
                    未返回任何配置参数
                  </div>
                ) : (
                  <div className="rounded-xl border border-border overflow-hidden">
                    <Table>
                      <TableHeader>
                        <TableRow className="hover:bg-transparent">
                          <TableHead>参数</TableHead>
                          <TableHead className="text-right">取值</TableHead>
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
    <Dialog
      open={Boolean(pending)}
      onOpenChange={(open) => {
        if (!open && !submitting) setPending(null);
      }}
    >
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{pending ? CONTROL_COPY[pending].title : "运行控制"}</DialogTitle>
          <DialogDescription>
            {pending
              ? `${s?.label || s?.strategy_id || ""}：${CONTROL_COPY[pending].description}`
              : ""}
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button
            variant="outline"
            onClick={() => setPending(null)}
            disabled={submitting}
          >
            取消
          </Button>
          <Button
            variant={pending ? CONTROL_COPY[pending].variant : "secondary"}
            onClick={() => pending && applyControl(pending)}
            disabled={submitting || controlsOffline || !pending}
          >
            {submitting ? "应用中…" : pending ? CONTROL_COPY[pending].confirm : "确认"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
    </>
  );
}
