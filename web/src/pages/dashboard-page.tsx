import { useMemo, useState, type ComponentType } from "react"
import { Link } from "react-router-dom"
import { Activity, ArrowRight, CircleDollarSign, Database, Target, TrendingDown } from "lucide-react"
import { useReport } from "@/hooks/queries"
import { cumulativeSeries, dailySeries, metricsFor } from "@/lib/metrics"
import type { TradeEnvironment, TradeRecord } from "@/types/api"
import { formatFullTime, formatPercent, formatPrice, formatUsdc } from "@/lib/format"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/page-header"
import { PageSkeleton, QueryError } from "@/components/query-state"
import { EquityChart } from "@/components/dashboard/equity-chart"
import { DailyChart } from "@/components/dashboard/daily-chart"
import { MetricsTable } from "@/components/dashboard/metrics-table"
import { TradeStatusBadge } from "@/components/orders/trade-status-badge"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"

function MetricCard({ title, value, detail, icon: Icon, large = false, tone }: {
  title: string
  value: string
  detail: string
  icon: ComponentType<{ className?: string }>
  large?: boolean
  tone?: "positive" | "negative"
}) {
  return (
    <Card className="relative overflow-hidden gap-0 py-5">
      <CardHeader className="flex flex-row items-center justify-between px-5">
        <CardTitle className="text-sm font-medium text-muted-foreground">{title}</CardTitle>
        <Icon className="size-4 text-muted-foreground" />
      </CardHeader>
      <CardContent className="px-5 pt-4">
        <div className={cn("font-semibold tracking-[-0.035em]", large ? "text-4xl sm:text-5xl" : "text-3xl", tone === "positive" && "text-success-text", tone === "negative" && "text-negative")}>{value}</div>
        <p className="mt-2.5 text-xs leading-5 text-muted-foreground">{detail}</p>
      </CardContent>
    </Card>
  )
}

export function DashboardPage() {
  const [days, setDays] = useState(30)
  const [environment, setEnvironment] = useState<TradeEnvironment>("live")
  const [symbol, setSymbol] = useState("ALL")
  const [execution, setExecution] = useState("ALL")
  const report = useReport(days)

  const environmentRecords = useMemo(
    () => report.records.filter((record) => record.environment === environment),
    [report.records, environment],
  )
  const symbols = useMemo(
    () => [...new Set(environmentRecords.map((record) => record.symbol))].sort(),
    [environmentRecords],
  )
  const filtered = useMemo(() => environmentRecords.filter((record) =>
    (symbol === "ALL" || record.symbol === symbol) && (execution === "ALL" || record.execution === execution),
  ), [environmentRecords, symbol, execution])
  const metrics = useMemo(() => metricsFor(filtered), [filtered])
  const equity = useMemo(() => cumulativeSeries(filtered), [filtered])
  const daily = useMemo(() => dailySeries(filtered), [filtered])
  const recent = useMemo(() => [...filtered].sort((a, b) => b.created - a.created).slice(0, 8), [filtered])

  if (report.isLoading && !report.data) return <PageSkeleton />
  if (report.isError && !report.data) return <QueryError error={report.error} retry={() => void report.refetch()} />

  return (
    <div className={cn("space-y-6", report.isFetching && "opacity-70 transition-opacity")}>
      <PageHeader
        title="交易总览"
        description={environment === "live" ? "真实资金订单的净已实现盈亏与执行质量；不包含任何影子模拟收益。" : "独立的影子策略研究视图；PreOpen、InPlay Taker 与 Maker 严格成交不与实盘合并。"}
        actions={<Badge variant="outline" className="h-8 gap-1.5 px-3"><Database className="size-3.5" />近 {days} 天 · {filtered.length} 条记录</Badge>}
      />

      <div className="flex flex-col gap-3 rounded-xl border bg-card p-3 xl:flex-row xl:items-center">
        <Tabs value={environment} onValueChange={(value) => { setEnvironment(value as TradeEnvironment); setSymbol("ALL") }}>
          <TabsList className="grid w-full grid-cols-2 xl:w-64"><TabsTrigger value="live" className="min-h-9">实盘</TabsTrigger><TabsTrigger value="shadow" className="min-h-9">影子盘</TabsTrigger></TabsList>
        </Tabs>
        <div className="grid flex-1 grid-cols-1 gap-3 sm:grid-cols-3 xl:ml-auto xl:flex xl:flex-none">
          <Select value={String(days)} onValueChange={(value) => setDays(Number(value))}>
            <SelectTrigger className="w-full min-h-10 xl:w-36" aria-label="时间范围"><SelectValue>{`近 ${days} 天`}</SelectValue></SelectTrigger>
            <SelectContent>{[7, 30, 90].map((value) => <SelectItem key={value} value={String(value)}>近 {value} 天</SelectItem>)}</SelectContent>
          </Select>
          <Select value={symbol} onValueChange={(value) => { if (value !== null) setSymbol(value) }}>
            <SelectTrigger className="w-full min-h-10 xl:w-36" aria-label="标的筛选"><SelectValue>{symbol === "ALL" ? "全部标的" : symbol}</SelectValue></SelectTrigger>
            <SelectContent><SelectItem value="ALL">全部标的</SelectItem>{symbols.map((item) => <SelectItem key={item} value={item}>{item}</SelectItem>)}</SelectContent>
          </Select>
          <Select value={execution} onValueChange={(value) => { if (value !== null) setExecution(value) }}>
            <SelectTrigger className="w-full min-h-10 xl:w-36" aria-label="执行方式"><SelectValue>{execution === "ALL" ? "全部执行方式" : execution}</SelectValue></SelectTrigger>
            <SelectContent><SelectItem value="ALL">全部执行方式</SelectItem><SelectItem value="Taker">Taker</SelectItem><SelectItem value="Maker">Maker</SelectItem></SelectContent>
          </Select>
        </div>
      </div>

      <section aria-label="核心指标" className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard title={environment === "live" ? "实盘净已实现盈亏" : "影子净已实现盈亏"} value={formatUsdc(metrics.pnl, 4, true).replace(" USDC", "")} detail={`USDC · 实际投入 ${formatUsdc(metrics.stake)} · ROI ${formatPercent(metrics.roi, 2, true)}`} icon={CircleDollarSign} large tone={metrics.pnl > 0 ? "positive" : metrics.pnl < 0 ? "negative" : undefined} />
        <MetricCard title="成交与结算" value={`${metrics.fills} 笔`} detail={`${metrics.attempts} 次尝试 · ${metrics.pending} 笔待结算 · 成交率 ${formatPercent(metrics.fillRate)}`} icon={Activity} />
        <MetricCard title="已结算胜率" value={formatPercent(metrics.winRate)} detail={`${metrics.wins} 胜 / ${metrics.losses} 负 · 盈亏比 ${metrics.profitFactor === null ? "—" : metrics.profitFactor.toFixed(2)}`} icon={Target} />
        <MetricCard title="最大回撤" value={formatUsdc(metrics.maxDrawdown, 4)} detail="按成交顺序的累计已实现 PnL 峰值回撤" icon={TrendingDown} tone={metrics.maxDrawdown < 0 ? "negative" : undefined} />
      </section>

      {!filtered.length ? (
        <Empty className="min-h-80 bg-card">
          <EmptyHeader><EmptyMedia variant="icon"><Database /></EmptyMedia><EmptyTitle>当前范围没有{environment === "live" ? "实盘" : "影子"}记录</EmptyTitle><EmptyDescription>可切换环境、扩大时间范围或清除筛选。空账本不会使用演示数据填充。</EmptyDescription></EmptyHeader>
          {environment === "live" && report.records.some((record) => record.environment === "shadow") && <EmptyContent><Button variant="outline" onClick={() => { setEnvironment("shadow"); setSymbol("ALL") }}>查看影子盘数据<ArrowRight /></Button></EmptyContent>}
        </Empty>
      ) : (
        <>
          <div className="grid min-w-0 gap-5 2xl:grid-cols-[minmax(0,1.65fr)_minmax(380px,1fr)]">
            <EquityChart points={equity} />
            <Card className="min-w-0 gap-0 overflow-hidden py-0">
              <CardHeader className="px-5 py-5"><CardTitle className="text-base">按标的汇总</CardTitle><CardDescription className="mt-1.5">胜率只使用已结算订单，投入回报按实际成交额计算。</CardDescription></CardHeader>
              <CardContent className="overflow-x-auto px-3 pb-4"><MetricsTable records={filtered} groupBy="symbol" /></CardContent>
            </Card>
          </div>
          <div className="grid min-w-0 gap-5 2xl:grid-cols-[minmax(0,1.65fr)_minmax(380px,1fr)]">
            <DailyChart rows={daily} />
            <Card className="min-w-0 gap-0 overflow-hidden py-0">
              <CardHeader className="px-5 py-5"><CardTitle className="text-base">策略与版本表现</CardTitle><CardDescription className="mt-1.5">按策略语义版本或 InPlay Profile 分组，避免混淆版本。</CardDescription></CardHeader>
              <CardContent className="max-h-[380px] overflow-auto px-3 pb-4"><MetricsTable records={filtered} groupBy="version" /></CardContent>
            </Card>
          </div>
        </>
      )}

      <Card className="min-w-0 gap-0 overflow-hidden py-0">
        <CardHeader className="flex flex-row items-center justify-between px-5 py-5">
          <div><CardTitle className="text-base">最近订单</CardTitle><CardDescription className="mt-1.5">当前筛选范围内最近 8 条记录。</CardDescription></div>
          <Button variant="outline" size="sm" render={<Link to="/orders" />}>全部订单<ArrowRight /></Button>
        </CardHeader>
        <CardContent className="overflow-x-auto p-0">
          <Table>
            <TableHeader><TableRow><TableHead className="pl-5">时间（UTC+8）</TableHead><TableHead>策略 / 版本</TableHead><TableHead>标的</TableHead><TableHead>方向</TableHead><TableHead>结果</TableHead><TableHead className="text-right">成交价</TableHead><TableHead className="pr-5 text-right">净盈亏</TableHead></TableRow></TableHeader>
            <TableBody>{recent.map((record: TradeRecord) => <TableRow key={record.key}>
              <TableCell className="whitespace-nowrap pl-5">{formatFullTime(record.created)}</TableCell>
              <TableCell><span className="font-medium">{record.strategy}</span><span className="mt-0.5 block max-w-44 truncate text-xs text-muted-foreground">{record.version}</span></TableCell>
              <TableCell className="font-medium">{record.symbol}</TableCell><TableCell>{record.side}</TableCell><TableCell><TradeStatusBadge record={record} /></TableCell>
              <TableCell className="numeric text-right">{formatPrice(record.price)}</TableCell>
              <TableCell className={cn("numeric whitespace-nowrap pr-5 text-right font-medium", (record.pnl ?? 0) > 0 && "text-success-text", (record.pnl ?? 0) < 0 && "text-negative")}>{record.filled && record.pnl !== null ? formatUsdc(record.pnl, 4, true) : "—"}</TableCell>
            </TableRow>)}</TableBody>
          </Table>
        </CardContent>
      </Card>

      {report.data && <p className="text-xs leading-5 text-muted-foreground">数据源：{report.data.meta.source} · 导出时间 {formatFullTime(report.data.meta.exportedAt)}。{report.data.meta.versionNote}</p>}
    </div>
  )
}
