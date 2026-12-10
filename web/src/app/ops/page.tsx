"use client";

import * as React from "react";
import {
  Activity,
  CalendarClock,
  CheckCircle2,
  Cpu,
  Database,
  ExternalLink,
  FileBarChart2,
  HardDrive,
  Loader2,
  Radio,
  Server,
  XCircle,
} from "lucide-react";
import { toast } from "sonner";
import { describeApiError, fetchOps, runLatencyProbe } from "@/lib/api";
import type { MaintenanceRun, OpsResponse } from "@/lib/types";
import {
  formatBytes,
  formatDurationSec,
  formatInt,
  formatLatencyMs,
  formatPct,
  formatUsd,
  pnlColorClass,
} from "@/lib/format";
import { useTerminal } from "@/components/providers";
import { LatencyChart } from "@/components/charts/latency-chart";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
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

function formatMb(mb: number | null | undefined): string {
  if (mb === null || mb === undefined || !Number.isFinite(mb)) return "—";
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb.toFixed(0)} MB`;
}

function walletDelta(run: MaintenanceRun): number | null {
  if (
    run.wallet_before_usdc === null ||
    run.wallet_before_usdc === undefined ||
    run.wallet_after_usdc === null ||
    run.wallet_after_usdc === undefined
  ) {
    return null;
  }
  return run.wallet_after_usdc - run.wallet_before_usdc;
}

function StatRow({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
      <span className="text-muted-foreground">{label}</span>
      <span className="truncate font-medium text-foreground">{children}</span>
    </div>
  );
}

export default function OpsPage() {
  const { refreshTick, setDataSource, setIsRefreshing, markUpdated } =
    useTerminal();

  const [data, setData] = React.useState<OpsResponse | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [probing, setProbing] = React.useState(false);

  React.useEffect(() => {
    let active = true;
    setIsRefreshing(true);

    fetchOps()
      .then((res) => {
        if (!active) return;
        setData(res);
        setDataSource(res.data_source);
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
  }, [refreshTick, setDataSource, setIsRefreshing, markUpdated]);

  const handleRunProbe = async () => {
    setProbing(true);
    try {
      const { data: latency, offline } = await runLatencyProbe();
      setData((prev) => (prev ? { ...prev, latency } : prev));
      const summary = `已采样 ${latency.endpoints.length} 个端点 · 时钟偏移 ${formatLatencyMs(latency.clock_skew_ms)}`;
      if (offline) {
        toast.warning("离线预览 · 模拟探测", {
          description: `FastAPI 不可达，以下延迟并非真实测量值。${summary}`,
        });
      } else {
        toast.success("实时网络探测完成", { description: summary });
      }
    } catch (err) {
      toast.error("延迟探测失败", {
        description: describeApiError(err),
      });
    } finally {
      setProbing(false);
    }
  };

  const server = data?.server;
  const sqlite = server?.sqlite;
  const systemd = server?.systemd;
  const maintCfg = data?.daily_maintenance_config;
  const latency = data?.latency ?? null;
  const hasLatency = latency !== null && latency.endpoints.length > 0;

  const maintTasks = [
    { key: "unclaimed_redeem_sweep", label: "未认领赎回清扫" },
    { key: "portfolio_rebalance", label: "组合再平衡" },
    { key: "cold_telemetry_archive", label: "冷数据归档" },
    { key: "sqlite_backup", label: "SQLite 备份" },
    { key: "env_audit", label: "环境审计" },
  ] as const;

  return (
    <div className="space-y-5">
      {/* Host, SQLite & Systemd Health Grid */}
      <section className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {/* Host Resources Card */}
        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Server className="h-4 w-4 text-primary" strokeWidth={1.75} />
                主机与算力
              </CardTitle>
              <CardDescription className="font-mono text-[11px]">
                {server ? `${server.hostname} · ${server.os}` : "正在加载主机信息…"}
              </CardDescription>
            </div>
            {server?.uptime_human && (
              <Badge variant="muted" className="font-mono text-[10px]">
                已运行 {server.uptime_human}
              </Badge>
            )}
          </CardHeader>
          <CardContent className="space-y-3.5 pt-2">
            {loading || !server ? (
              <div className="space-y-2.5">
                <Skeleton className="h-8 w-full" />
                <Skeleton className="h-8 w-full" />
                <Skeleton className="h-8 w-full" />
              </div>
            ) : (
              <>
                <div className="flex items-center justify-between font-mono text-xs">
                  <span className="inline-flex items-center gap-1.5 text-muted-foreground">
                    <Cpu className="h-3.5 w-3.5" strokeWidth={1.75} />
                    CPU 负载（{server.cpu_cores} 核）
                  </span>
                  <span className="tabular-nums text-foreground">
                    {server.cpu_load_1m.toFixed(2)}
                    {server.cpu_load_5m !== undefined
                      ? ` / ${server.cpu_load_5m.toFixed(2)}`
                      : ""}
                  </span>
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between font-mono text-[11px] tabular-nums">
                    <span className="text-muted-foreground">内存（RAM）</span>
                    <span className="text-foreground">
                      {formatBytes(server.ram_used_bytes)} /{" "}
                      {formatBytes(server.ram_total_bytes)} (
                      {formatPct(server.ram_pct)})
                    </span>
                  </div>
                  <Progress
                    value={server.ram_pct}
                    indicatorClassName={
                      server.ram_pct > 85 ? "bg-rose-500" : "bg-cyan-500"
                    }
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between font-mono text-[11px] tabular-nums">
                    <span className="inline-flex items-center gap-1 text-muted-foreground">
                      <HardDrive className="h-3 w-3" strokeWidth={1.75} />
                      磁盘存储
                    </span>
                    <span className="text-foreground">
                      {formatBytes(server.disk_used_bytes)} /{" "}
                      {formatBytes(server.disk_total_bytes)} (
                      {formatPct(server.disk_pct)})
                    </span>
                  </div>
                  <Progress
                    value={server.disk_pct}
                    indicatorClassName={
                      server.disk_pct > 85 ? "bg-rose-500" : "bg-emerald-500"
                    }
                  />
                </div>

                <div className="flex items-center justify-between border-t border-border/70 pt-2.5 font-mono text-[11px] tabular-nums text-muted-foreground">
                  <span>文件描述符（NOFILE）</span>
                  <span className="text-foreground">
                    {server.open_fds !== undefined
                      ? `${formatInt(server.open_fds)} / `
                      : ""}
                    {server.nofile_soft ? formatInt(server.nofile_soft) : "—"}
                  </span>
                </div>
              </>
            )}
          </CardContent>
        </Card>

        {/* SQLite WAL Ledger Card */}
        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Database className="h-4 w-4 text-primary" strokeWidth={1.75} />
                SQLite WAL 账本
              </CardTitle>
              <CardDescription className="truncate font-mono text-[11px]">
                {sqlite?.db_path || "data/poly_mm_ledger.sqlite3"}
              </CardDescription>
            </div>
            <Badge
              variant={
                (sqlite?.integrity || "ok").toLowerCase() === "ok"
                  ? "emerald"
                  : "rose"
              }
              className="font-mono text-[10px] uppercase"
            >
              {sqlite?.integrity || "OK"}
            </Badge>
          </CardHeader>
          <CardContent className="pt-2">
            {loading || !sqlite ? (
              <div className="space-y-2.5">
                <Skeleton className="h-8 w-full" />
                <Skeleton className="h-8 w-full" />
                <Skeleton className="h-8 w-full" />
              </div>
            ) : (
              <div className="space-y-2.5 font-mono text-xs tabular-nums">
                <div className="flex items-center justify-between rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                  <span className="text-muted-foreground">日志模式</span>
                  <Badge variant="cyan" className="font-mono text-[10px]">
                    {sqlite.journal_mode}
                  </Badge>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                  <span className="text-muted-foreground">数据库大小</span>
                  <span className="font-medium text-foreground">
                    {formatBytes(sqlite.file_size_bytes)}
                  </span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                  <span className="text-muted-foreground">WAL 缓冲区大小</span>
                  <span className="font-medium text-foreground">
                    {formatBytes(sqlite.wal_size_bytes)}
                  </span>
                </div>
                {server?.open_checkpoints !== undefined && (
                  <StatRow label="开放检查点">
                    {formatInt(server.open_checkpoints)}
                  </StatRow>
                )}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Systemd Service Status Card */}
        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-primary" strokeWidth={1.75} />
                Systemd 守护进程
              </CardTitle>
              <CardDescription className="font-mono text-[11px]">
                {systemd?.service_name || "poly-mm-nautilus.service"}
              </CardDescription>
            </div>
            <Badge
              variant={
                (systemd?.active_state || "").toLowerCase() === "active"
                  ? "emerald"
                  : "amber"
              }
              className="font-mono text-[10px] uppercase"
            >
              {systemd?.active_state || "unknown"}
            </Badge>
          </CardHeader>
          <CardContent className="pt-2">
            {loading || !systemd ? (
              <div className="space-y-2.5">
                <Skeleton className="h-8 w-full" />
                <Skeleton className="h-8 w-full" />
                <Skeleton className="h-8 w-full" />
              </div>
            ) : (
              <div className="space-y-2.5 font-mono text-xs tabular-nums">
                <div className="flex items-center justify-between rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                  <span className="text-muted-foreground">子状态</span>
                  <span className="font-medium text-emerald-700 dark:text-emerald-400">
                    {systemd.sub_state || systemd.active_state}
                  </span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                  <span className="text-muted-foreground">进程 PID / RSS</span>
                  <span className="font-medium text-foreground">
                    {systemd.pid ?? "—"}
                    {systemd.memory_human ? ` · ${systemd.memory_human}` : ""}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2.5">
                  <div className="rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                    <div className="text-[10px] uppercase tracking-wider text-muted-foreground">
                      重启次数
                    </div>
                    <div
                      className={`mt-0.5 font-medium ${
                        (systemd.n_restarts ?? 0) > 0
                          ? "text-amber-600 dark:text-amber-400"
                          : "text-foreground"
                      }`}
                    >
                      {systemd.n_restarts !== undefined
                        ? formatInt(systemd.n_restarts)
                        : "—"}
                    </div>
                  </div>
                  <div className="rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                    <div className="text-[10px] uppercase tracking-wider text-muted-foreground">
                      近期错误
                    </div>
                    <div
                      className={`mt-0.5 font-medium ${
                        (systemd.recent_error_count ?? 0) > 0
                          ? "text-rose-600 dark:text-rose-400"
                          : "text-foreground"
                      }`}
                    >
                      {systemd.recent_error_count !== undefined
                        ? formatInt(systemd.recent_error_count)
                        : "—"}
                    </div>
                  </div>
                </div>
                <StatRow label="内存 High / Max">
                  {formatMb(systemd.memory_high_mb)} / {formatMb(systemd.memory_max_mb)}
                </StatRow>
                {systemd.started_at && (
                  <StatRow label="启动时间">{systemd.started_at}</StatRow>
                )}
              </div>
            )}
          </CardContent>
        </Card>
      </section>

      {/* 网络延迟基准 Panel */}
      <Card>
        <CardHeader className="flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Radio className="h-4 w-4 text-primary" strokeWidth={1.75} />
              网络延迟基准
            </CardTitle>
            <CardDescription className="font-mono text-[11px]">
              {latency
                ? `上次探测 ${latency.timestamp_utc ? new Date(latency.timestamp_utc).toLocaleString("zh-CN", { hour12: false }) : "—"} · 时钟偏移：${formatLatencyMs(latency.clock_skew_ms)}（${latency.clock_source || "NTP"}）· 路由：${latency.proxy_url || "直连"}`
                : "Polymarket CLOB、Gamma、Relayer、Binance 与 Telegram 往返探测"}
            </CardDescription>
          </div>
          <Button
            variant="default"
            size="sm"
            onClick={handleRunProbe}
            disabled={probing}
          >
            {probing ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.75} />
            ) : (
              <Radio className="h-3.5 w-3.5" strokeWidth={1.75} />
            )}
            {probing ? "正在探测端点…" : "运行实时探测"}
          </Button>
        </CardHeader>
        <CardContent className="px-0 pb-2">
          {loading || !data ? (
            <div className="space-y-2 px-5 pb-4">
              {Array.from({ length: 5 }).map((_, i) => (
                <Skeleton key={i} className="h-9 w-full" />
              ))}
            </div>
          ) : !hasLatency ? (
            <div className="mx-5 mb-4 flex flex-col items-center gap-3 rounded-xl border border-dashed border-border px-6 py-10 text-center">
              <div className="flex h-10 w-10 items-center justify-center rounded-full border border-primary/30 bg-primary/10">
                <Radio className="h-4 w-4 text-primary" strokeWidth={1.75} />
              </div>
              <div className="space-y-1">
                <p className="text-sm font-medium text-foreground">
                  {latency === null
                    ? "尚未记录任何网络探测"
                    : "上次探测未返回任何端点"}
                </p>
                <p className="max-w-md text-xs text-muted-foreground">
                  点击 <span className="font-medium text-foreground">运行实时探测</span>{" "}
                  从本机测量 Polymarket CLOB、Gamma、Relayer 与 Telegram 的 TTFB P50/P95、抖动与时钟偏移。
                </p>
              </div>
              <Button
                variant="default"
                size="sm"
                onClick={handleRunProbe}
                disabled={probing}
              >
                {probing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.75} />
                ) : (
                  <Radio className="h-3.5 w-3.5" strokeWidth={1.75} />
                )}
                {probing ? "正在探测端点…" : "运行实时探测"}
              </Button>
            </div>
          ) : (
            <>
              {/* 延迟可视化：P50 / P95 条形 + 成功率折线 */}
              <div className="px-5 pb-2">
                <LatencyChart endpoints={latency.endpoints} />
              </div>
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>端点</TableHead>
                    <TableHead className="text-right">P50</TableHead>
                    <TableHead className="text-right">P95</TableHead>
                    <TableHead className="text-right">抖动</TableHead>
                    <TableHead className="text-right">成功率</TableHead>
                    <TableHead className="text-right">HTTP 状态</TableHead>
                  </TableRow>
                </TableHeader>
              <TableBody>
                {latency.endpoints.map((ep) => (
                  <TableRow key={ep.name}>
                    <TableCell>
                      <div className="font-medium text-foreground">
                        {ep.name}
                      </div>
                      {ep.url && (
                        <div className="font-mono text-[10px] text-muted-foreground">
                          {ep.url}
                        </div>
                      )}
                      {ep.error && (
                        <div className="font-mono text-[10px] text-rose-600 dark:text-rose-400">
                          {ep.error}
                        </div>
                      )}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-foreground">
                      {formatLatencyMs(ep.p50_ms)}
                    </TableCell>
                    <TableCell
                      className={`text-right font-mono text-xs tabular-nums ${
                        ep.p95_ms !== null && ep.p95_ms > 120
                          ? "text-amber-600 dark:text-amber-400"
                          : "text-foreground"
                      }`}
                    >
                      {formatLatencyMs(ep.p95_ms)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
                      {formatLatencyMs(ep.jitter_ms)}
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums">
                      <span
                        className={
                          ep.ok_rate_pct >= 99
                            ? "text-emerald-600 dark:text-emerald-400"
                            : "text-amber-600 dark:text-amber-400"
                        }
                      >
                        {formatPct(ep.ok_rate_pct)}
                      </span>
                    </TableCell>
                    <TableCell className="text-right">
                      <Badge
                        variant={
                          String(ep.http_status) === "200" ? "emerald" : "amber"
                        }
                        className="font-mono text-[10px]"
                      >
                        {ep.http_status ?? "ERR"}
                      </Badge>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            </>
          )}
        </CardContent>
      </Card>

      {/* Bottom Split: 每日 06:00 维护 + Tearsheet 报告 */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
        {/* 每日 06:00 维护 Panel */}
        <Card className="xl:col-span-2">
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle className="flex items-center gap-2">
                  <CalendarClock
                    className="h-4 w-4 text-primary"
                    strokeWidth={1.75}
                  />
                  每日 06:00 维护
                </CardTitle>
                <CardDescription>
                  定时家务流水线（{maintCfg?.schedule_bj || "06:00 北京时间"}）
                </CardDescription>
              </div>
            </div>
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {maintTasks.map((t) => {
                const enabled = maintCfg
                  ? maintCfg[t.key] !== false
                  : true;
                return (
                  <Badge
                    key={t.key}
                    variant={enabled ? "cyan" : "muted"}
                    className="font-mono text-[10px]"
                  >
                    {enabled ? (
                      <CheckCircle2 className="h-3 w-3" strokeWidth={1.75} />
                    ) : (
                      <XCircle className="h-3 w-3" strokeWidth={1.75} />
                    )}
                    {t.label}
                  </Badge>
                );
              })}
            </div>
          </CardHeader>
          <CardContent className="px-0 pb-2">
            {loading || !data ? (
              <div className="space-y-2 px-5 pb-4">
                {Array.from({ length: 4 }).map((_, i) => (
                  <Skeleton key={i} className="h-9 w-full" />
                ))}
              </div>
            ) : data.maintenance_runs.length === 0 ? (
              <div className="px-5 py-8 text-center font-mono text-xs text-muted-foreground">
                尚未记录任何维护运行
              </div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>时间（北京）</TableHead>
                    <TableHead>触发方式</TableHead>
                    <TableHead>状态</TableHead>
                    <TableHead className="text-right">耗时</TableHead>
                    <TableHead className="text-right">已赎回</TableHead>
                    <TableHead className="text-right">赎回笔数</TableHead>
                    <TableHead className="text-right">清理流水</TableHead>
                    <TableHead className="text-right">钱包变动</TableHead>
                    <TableHead className="text-right">环境评级</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {data.maintenance_runs.map((run, i) => {
                    const isOk = run.status.toUpperCase() === "OK";
                    const delta = walletDelta(run);
                    return (
                      <TableRow key={run.run_id ?? `${run.ts_bj}-${i}`}>
                        <TableCell className="font-mono text-[11px] tabular-nums text-muted-foreground whitespace-nowrap">
                          {run.ts_bj}
                        </TableCell>
                        <TableCell className="font-mono text-xs text-foreground">
                          {run.trigger}
                        </TableCell>
                        <TableCell>
                          <Badge
                            variant={isOk ? "emerald" : "rose"}
                            className="font-mono text-[10px]"
                          >
                            {run.status}
                          </Badge>
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
                          {formatDurationSec(run.duration_sec)}
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs tabular-nums text-emerald-700 dark:text-emerald-400">
                          {formatUsd(run.redeemed_usdc)}
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs tabular-nums text-foreground">
                          {run.redeemed_count !== undefined
                            ? formatInt(run.redeemed_count)
                            : "—"}
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
                          {run.tape_pruned !== undefined
                            ? formatInt(run.tape_pruned)
                            : "—"}
                        </TableCell>
                        <TableCell
                          className={`text-right font-mono text-xs tabular-nums whitespace-nowrap ${pnlColorClass(delta)}`}
                          title={
                            delta !== null
                              ? `${formatUsd(run.wallet_before_usdc)} → ${formatUsd(run.wallet_after_usdc)}`
                              : undefined
                          }
                        >
                          {delta !== null ? formatUsd(delta, { signed: true }) : "—"}
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs tabular-nums text-foreground">
                          {run.env_grade || "—"}
                          {run.env_score !== undefined
                            ? ` (${run.env_score})`
                            : ""}
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>

        {/* Tearsheet 报告 Panel */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FileBarChart2
                className="h-4 w-4 text-primary"
                strokeWidth={1.75}
              />
              Tearsheet 报告
            </CardTitle>
            <CardDescription>
              经 FastAPI 提供的 NautilusTrader Plotly HTML tearsheet
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2.5">
            {loading || !data ? (
              <div className="space-y-2.5">
                {Array.from({ length: 3 }).map((_, i) => (
                  <Skeleton key={i} className="h-16 w-full" />
                ))}
              </div>
            ) : data.reports.length === 0 ? (
              <div className="rounded-lg border border-dashed border-border py-10 text-center font-mono text-xs text-muted-foreground">
                尚未生成任何 tearsheet HTML 报告
              </div>
            ) : (
              data.reports.map((report) => {
                const href =
                  report.url || `/api/reports/${encodeURIComponent(report.name)}`;
                return (
                  <a
                    key={report.name}
                    href={href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="group flex items-start justify-between gap-3 rounded-xl border border-border/80 bg-secondary/35 p-3 transition-colors hover:border-primary/40 hover:bg-accent/55 cursor-pointer"
                  >
                    <div className="min-w-0">
                      <div className="truncate text-xs font-medium text-foreground group-hover:text-primary">
                        {report.title || report.name}
                      </div>
                      <div className="mt-1 truncate font-mono text-[10px] text-muted-foreground">
                        {report.name}
                      </div>
                      <div className="mt-1.5 flex items-center gap-2 font-mono text-[10px] text-muted-foreground">
                        {report.size_bytes !== undefined && (
                          <span>{formatBytes(report.size_bytes)}</span>
                        )}
                        {report.modified_bj && (
                          <>
                            <span>·</span>
                            <span>{report.modified_bj} BJ</span>
                          </>
                        )}
                      </div>
                    </div>
                    <ExternalLink
                      className="mt-0.5 h-3.5 w-3.5 shrink-0 text-muted-foreground transition-colors group-hover:text-primary"
                      strokeWidth={1.75}
                    />
                  </a>
                );
              })
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
