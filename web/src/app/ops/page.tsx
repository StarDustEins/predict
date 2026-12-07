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
import { fetchOps, runLatencyProbe } from "@/lib/api";
import type { OpsResponse } from "@/lib/types";
import {
  formatBytes,
  formatDurationSec,
  formatInt,
  formatLatencyMs,
  formatPct,
  formatUsd,
} from "@/lib/format";
import { useTerminal } from "@/components/providers";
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
      toast.success(
        offline ? "Offline Preview Probe Simulated" : "Live Network Probe Complete",
        {
          description: `${latency.endpoints.length} endpoints sampled · clock skew ${formatLatencyMs(latency.clock_skew_ms)}`,
        }
      );
    } catch (err) {
      toast.error("Latency probe failed", {
        description: err instanceof Error ? err.message : "Unknown error",
      });
    } finally {
      setProbing(false);
    }
  };

  const server = data?.server;
  const sqlite = server?.sqlite;
  const systemd = server?.systemd;
  const maintCfg = data?.daily_maintenance_config;

  const maintTasks = [
    { key: "unclaimed_redeem_sweep", label: "Unclaimed Redeem Sweep" },
    { key: "portfolio_rebalance", label: "Portfolio Rebalance" },
    { key: "cold_telemetry_archive", label: "Cold Telemetry Archive" },
    { key: "sqlite_backup", label: "SQLite Backup" },
    { key: "env_audit", label: "Env Audit" },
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
                Host &amp; Compute
              </CardTitle>
              <CardDescription className="font-mono text-[11px]">
                {server ? `${server.hostname} · ${server.os}` : "Loading host…"}
              </CardDescription>
            </div>
            {server?.uptime_human && (
              <Badge variant="muted" className="font-mono text-[10px]">
                up {server.uptime_human}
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
                    CPU Load ({server.cpu_cores} cores)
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
                    <span className="text-muted-foreground">Memory (RAM)</span>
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
                      Disk Storage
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
                  <span>File Descriptors (NOFILE)</span>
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
                SQLite WAL Ledger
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
                  <span className="text-muted-foreground">Journal Mode</span>
                  <Badge variant="cyan" className="font-mono text-[10px]">
                    {sqlite.journal_mode}
                  </Badge>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                  <span className="text-muted-foreground">Database Size</span>
                  <span className="font-medium text-foreground">
                    {formatBytes(sqlite.file_size_bytes)}
                  </span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                  <span className="text-muted-foreground">WAL Buffer Size</span>
                  <span className="font-medium text-foreground">
                    {formatBytes(sqlite.wal_size_bytes)}
                  </span>
                </div>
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
                Systemd Daemon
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
                  <span className="text-muted-foreground">Sub-State</span>
                  <span className="font-medium text-emerald-700 dark:text-emerald-400">
                    {systemd.sub_state || systemd.active_state}
                  </span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                  <span className="text-muted-foreground">Process PID / RSS</span>
                  <span className="font-medium text-foreground">
                    {systemd.pid ?? "—"}
                    {systemd.memory_human ? ` · ${systemd.memory_human}` : ""}
                  </span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border/70 bg-secondary/35 px-3 py-2">
                  <span className="text-muted-foreground">Started At</span>
                  <span className="truncate font-medium text-foreground">
                    {systemd.started_at || "—"}
                  </span>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </section>

      {/* Network Latency Benchmark Panel */}
      <Card>
        <CardHeader className="flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Radio className="h-4 w-4 text-primary" strokeWidth={1.75} />
              Network Latency Benchmark
            </CardTitle>
            <CardDescription className="font-mono text-[11px]">
              {data?.latency
                ? `Clock skew: ${formatLatencyMs(data.latency.clock_skew_ms)} (${data.latency.clock_source || "NTP"}) · Route: ${data.latency.proxy_url || "direct"}`
                : "Polymarket CLOB, Gamma, Relayer, Binance & Telegram round-trip probe"}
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
            {probing ? "Probing Endpoints…" : "Run Live Probe"}
          </Button>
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
                  <TableHead>Endpoint</TableHead>
                  <TableHead className="text-right">P50</TableHead>
                  <TableHead className="text-right">P95</TableHead>
                  <TableHead className="text-right">Jitter</TableHead>
                  <TableHead className="text-right">OK Rate</TableHead>
                  <TableHead className="text-right">HTTP Status</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.latency.endpoints.map((ep) => (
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
          )}
        </CardContent>
      </Card>

      {/* Bottom Split: Daily 06:00 Maintenance + Tearsheet Reports */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
        {/* Daily 06:00 Maintenance Panel */}
        <Card className="xl:col-span-2">
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <CardTitle className="flex items-center gap-2">
                  <CalendarClock
                    className="h-4 w-4 text-primary"
                    strokeWidth={1.75}
                  />
                  Daily 06:00 Maintenance
                </CardTitle>
                <CardDescription>
                  Scheduled housekeeping pipeline ({maintCfg?.schedule_bj || "06:00 Asia/Shanghai"})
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
                No maintenance runs recorded yet
              </div>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>Time (BJ)</TableHead>
                    <TableHead>Trigger</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead className="text-right">Duration</TableHead>
                    <TableHead className="text-right">Redeemed</TableHead>
                    <TableHead className="text-right">Env Grade</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {data.maintenance_runs.map((run, i) => {
                    const isOk = run.status.toUpperCase() === "OK";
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

        {/* Tearsheet Reports Panel */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FileBarChart2
                className="h-4 w-4 text-primary"
                strokeWidth={1.75}
              />
              Tearsheet Reports
            </CardTitle>
            <CardDescription>
              NautilusTrader Plotly HTML tearsheets served via FastAPI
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
                No tearsheet HTML reports generated yet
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
