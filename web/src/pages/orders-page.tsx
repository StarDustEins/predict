import { useMemo, useState } from "react"
import { ArrowDown, ArrowUp, ArrowUpDown, ChevronLeft, ChevronRight, Download, Search } from "lucide-react"
import { toast } from "sonner"
import { useReport } from "@/hooks/queries"
import { metricsFor, tradesToCsv } from "@/lib/metrics"
import type { TradeEnvironment, TradeRecord } from "@/types/api"
import { formatFullTime, formatPercent, formatPrice, formatUsdc } from "@/lib/format"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/page-header"
import { PageSkeleton, QueryError } from "@/components/query-state"
import { TradeStatusBadge } from "@/components/orders/trade-status-badge"
import { TradeDetailDialog } from "@/components/orders/trade-detail-dialog"
import { Card, CardContent } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"

type SortKey = "created" | "symbol" | "stake" | "pnl"
const PAGE_SIZE = 20
const resultLabels: Record<string, string> = { ALL: "全部结果", FILLED: "已成交", UNFILLED: "未成交 / 撤单", WIN: "已结算盈利", LOSS: "已结算亏损", PENDING: "待结算" }

function SortIcon({ column, active, descending }: { column: SortKey; active: SortKey; descending: boolean }) {
  if (column !== active) return <ArrowUpDown className="size-3.5" />
  return descending ? <ArrowDown className="size-3.5" /> : <ArrowUp className="size-3.5" />
}

function downloadCsv(records: TradeRecord[]) {
  const blob = new Blob([tradesToCsv(records)], { type: "text/csv;charset=utf-8" })
  const url = URL.createObjectURL(blob)
  const link = document.createElement("a")
  link.href = url
  link.download = `predict-orders-${new Date().toISOString().slice(0, 10)}.csv`
  link.click()
  URL.revokeObjectURL(url)
  toast.success(`已导出 ${records.length} 条当前筛选记录`)
}

export function OrdersPage() {
  const [days, setDays] = useState(30)
  const [environment, setEnvironment] = useState<TradeEnvironment>("live")
  const [symbol, setSymbol] = useState("ALL")
  const [execution, setExecution] = useState("ALL")
  const [result, setResult] = useState("ALL")
  const [query, setQuery] = useState("")
  const [sortKey, setSortKey] = useState<SortKey>("created")
  const [descending, setDescending] = useState(true)
  const [page, setPage] = useState(1)
  const [selected, setSelected] = useState<TradeRecord | null>(null)
  const report = useReport(days)

  const environmentRecords = useMemo(() => report.records.filter((record) => record.environment === environment), [report.records, environment])
  const symbols = useMemo(() => [...new Set(environmentRecords.map((record) => record.symbol))].sort(), [environmentRecords])
  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return environmentRecords.filter((record) => {
      if (symbol !== "ALL" && record.symbol !== symbol) return false
      if (execution !== "ALL" && record.execution !== execution) return false
      if (result === "FILLED" && !record.filled) return false
      if (result === "UNFILLED" && record.filled) return false
      if (result === "WIN" && record.won !== 1) return false
      if (result === "LOSS" && record.won !== 0) return false
      if (result === "PENDING" && (!record.filled || record.won !== null)) return false
      return !needle || `${record.id} ${record.version} ${record.strategy} ${record.symbol}`.toLowerCase().includes(needle)
    })
  }, [environmentRecords, symbol, execution, result, query])
  const sorted = useMemo(() => [...filtered].sort((a, b) => {
    const left = a[sortKey]
    const right = b[sortKey]
    // Missing settlement values always stay last instead of becoming zero PnL.
    if (left === null && right !== null) return 1
    if (right === null && left !== null) return -1
    let comparison = 0
    if (typeof left === "string" && typeof right === "string") comparison = left.localeCompare(right)
    else if (left !== null && right !== null) comparison = left < right ? -1 : left > right ? 1 : 0
    return (descending ? -comparison : comparison) || a.key.localeCompare(b.key)
  }), [filtered, sortKey, descending])
  const metrics = useMemo(() => metricsFor(filtered), [filtered])
  const pageCount = Math.max(1, Math.ceil(sorted.length / PAGE_SIZE))
  const currentPage = Math.min(page, pageCount)
  const pageRows = sorted.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE)

  function sortBy(key: SortKey) {
    if (key === sortKey) setDescending((value) => !value)
    else { setSortKey(key); setDescending(true) }
  }

  if (report.isLoading && !report.data) return <PageSkeleton />
  if (report.isError && !report.data) return <QueryError error={report.error} retry={() => void report.refetch()} />

  return (
    <div className="space-y-6">
      <PageHeader title="订单明细" description="检索实盘与影子账本，查看脱敏成交上下文；CSV 导出严格沿用当前筛选范围。" actions={<Button variant="outline" onClick={() => downloadCsv(sorted)} disabled={!sorted.length}><Download />导出 CSV</Button>} />
      <Card><CardContent className="grid grid-cols-2 gap-5 p-5 lg:grid-cols-4">
        <div><p className="text-xs text-muted-foreground">筛选后记录</p><p className="mt-1 text-2xl font-semibold">{metrics.attempts}</p><p className="mt-1 text-xs text-muted-foreground">成交 {metrics.fills} · 未成交 {metrics.rejected}</p></div>
        <div><p className="text-xs text-muted-foreground">净已实现盈亏</p><p className={cn("mt-1 text-2xl font-semibold", metrics.pnl > 0 && "text-success-text", metrics.pnl < 0 && "text-negative")}>{formatUsdc(metrics.pnl, 4, true)}</p><p className="mt-1 text-xs text-muted-foreground">投入 {formatUsdc(metrics.stake)}</p></div>
        <div><p className="text-xs text-muted-foreground">已结算胜率</p><p className="mt-1 text-2xl font-semibold">{formatPercent(metrics.winRate)}</p><p className="mt-1 text-xs text-muted-foreground">{metrics.wins} 胜 / {metrics.losses} 负 · {metrics.pending} 待结算</p></div>
        <div><p className="text-xs text-muted-foreground">平均已结算盈亏</p><p className="mt-1 text-2xl font-semibold">{formatUsdc(metrics.averagePnl, 4, true)}</p><p className="mt-1 text-xs text-muted-foreground">盈亏比 {metrics.profitFactor?.toFixed(2) ?? "—"}</p></div>
      </CardContent></Card>

      <div className="space-y-3 rounded-xl border bg-card p-3">
        <div className="flex flex-col gap-3 xl:flex-row xl:items-center">
          <Tabs value={environment} onValueChange={(value) => { setEnvironment(value as TradeEnvironment); setSymbol("ALL"); setPage(1) }}><TabsList className="grid w-full grid-cols-2 xl:w-64"><TabsTrigger value="live" className="min-h-9">实盘订单</TabsTrigger><TabsTrigger value="shadow" className="min-h-9">影子订单</TabsTrigger></TabsList></Tabs>
          <div className="relative flex-1"><Search className="pointer-events-none absolute left-3 top-3 size-4 text-muted-foreground" /><Input value={query} onChange={(event) => { setQuery(event.target.value); setPage(1) }} placeholder="搜索订单标识、标的、版本或 Profile" aria-label="搜索订单" className="h-10 pl-9" /></div>
          <Select value={String(days)} onValueChange={(value) => { setDays(Number(value)); setPage(1) }}><SelectTrigger className="min-h-10 w-full xl:w-32" aria-label="订单时间范围"><SelectValue>{`近 ${days} 天`}</SelectValue></SelectTrigger><SelectContent>{[7, 30, 90].map((value) => <SelectItem key={value} value={String(value)}>近 {value} 天</SelectItem>)}</SelectContent></Select>
        </div>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <Select value={symbol} onValueChange={(value) => { if (value !== null) { setSymbol(value); setPage(1) } }}><SelectTrigger className="min-h-10 w-full" aria-label="订单标的"><SelectValue>{symbol === "ALL" ? "全部标的" : symbol}</SelectValue></SelectTrigger><SelectContent><SelectItem value="ALL">全部标的</SelectItem>{symbols.map((item) => <SelectItem key={item} value={item}>{item}</SelectItem>)}</SelectContent></Select>
          <Select value={execution} onValueChange={(value) => { if (value !== null) { setExecution(value); setPage(1) } }}><SelectTrigger className="min-h-10 w-full" aria-label="订单执行方式"><SelectValue>{execution === "ALL" ? "Taker + Maker" : execution === "Taker" ? "仅 Taker" : "仅 Maker"}</SelectValue></SelectTrigger><SelectContent><SelectItem value="ALL">Taker + Maker</SelectItem><SelectItem value="Taker">仅 Taker</SelectItem><SelectItem value="Maker">仅 Maker</SelectItem></SelectContent></Select>
          <Select value={result} onValueChange={(value) => { if (value !== null) { setResult(value); setPage(1) } }}><SelectTrigger className="min-h-10 w-full" aria-label="订单结果"><SelectValue>{resultLabels[result]}</SelectValue></SelectTrigger><SelectContent><SelectItem value="ALL">全部结果</SelectItem><SelectItem value="FILLED">已成交</SelectItem><SelectItem value="UNFILLED">未成交 / 撤单</SelectItem><SelectItem value="WIN">已结算盈利</SelectItem><SelectItem value="LOSS">已结算亏损</SelectItem><SelectItem value="PENDING">待结算</SelectItem></SelectContent></Select>
        </div>
      </div>

      <Card className="gap-0 overflow-hidden py-0">
        <div className="flex items-center justify-between gap-3 border-b px-5 py-4"><p className="text-sm text-muted-foreground">共 <strong className="text-foreground">{sorted.length}</strong> 条，按{sortKey === "created" ? "时间" : sortKey === "symbol" ? "标的" : sortKey === "stake" ? "投入" : "盈亏"}{descending ? "降序" : "升序"}</p><Badge variant="outline">{environment === "live" ? "真实账本" : "影子账本"}</Badge></div>
        <div className="overflow-x-auto">
          <Table className="min-w-[1080px]">
            <TableHeader><TableRow>
              <TableHead className="pl-5"><Button variant="ghost" size="sm" className="-ml-3" onClick={() => sortBy("created")}>时间（UTC+8）<SortIcon active={sortKey} descending={descending} column="created" /></Button></TableHead>
              <TableHead>策略 / 版本</TableHead>
              <TableHead><Button variant="ghost" size="sm" className="-ml-3" onClick={() => sortBy("symbol")}>标的<SortIcon active={sortKey} descending={descending} column="symbol" /></Button></TableHead>
              <TableHead>方向</TableHead><TableHead>结果</TableHead><TableHead className="text-right">成交价 / 限价</TableHead>
              <TableHead className="text-right"><Button variant="ghost" size="sm" className="-mr-3" onClick={() => sortBy("stake")}>投入<SortIcon active={sortKey} descending={descending} column="stake" /></Button></TableHead>
              <TableHead className="text-right">概率 / EV</TableHead>
              <TableHead className="pr-5 text-right"><Button variant="ghost" size="sm" className="-mr-3" onClick={() => sortBy("pnl")}>净盈亏<SortIcon active={sortKey} descending={descending} column="pnl" /></Button></TableHead>
            </TableRow></TableHeader>
            <TableBody>{pageRows.map((record) => <TableRow key={record.key}>
              <TableCell className="whitespace-nowrap pl-5"><Button variant="link" className="h-auto p-0 font-normal text-foreground" onClick={() => setSelected(record)}>{formatFullTime(record.created)}</Button><span className="mt-1 block text-[11px] text-muted-foreground">{record.execution}</span></TableCell>
              <TableCell><span className="font-medium">{record.strategy}</span><span className="mt-1 block max-w-48 truncate text-xs text-muted-foreground" title={record.version}>{record.version}</span></TableCell>
              <TableCell className="font-semibold">{record.symbol}</TableCell><TableCell>{record.side}</TableCell><TableCell><TradeStatusBadge record={record} /></TableCell>
              <TableCell className="numeric whitespace-nowrap text-right">{formatPrice(record.price)}<span className="text-muted-foreground"> / {formatPrice(record.limitPrice)}</span></TableCell>
              <TableCell className="numeric whitespace-nowrap text-right">{formatUsdc(record.filled ? record.stake : record.requested, 4)}{!record.filled && <span className="block text-[11px] text-muted-foreground">请求金额</span>}</TableCell>
              <TableCell className="numeric whitespace-nowrap text-right">{formatPercent(record.probability)}<span className="block text-[11px] text-muted-foreground">EV {formatPercent(record.ev, 2)}</span></TableCell>
              <TableCell className={cn("numeric whitespace-nowrap pr-5 text-right font-medium", (record.pnl ?? 0) > 0 && "text-success-text", (record.pnl ?? 0) < 0 && "text-negative")}>{record.filled && record.pnl !== null ? formatUsdc(record.pnl, 4, true) : "—"}</TableCell>
            </TableRow>)}</TableBody>
          </Table>
          {!pageRows.length && <Empty className="min-h-64 border-0"><EmptyHeader><EmptyTitle>没有匹配订单</EmptyTitle><EmptyDescription>调整搜索词、结果、标的或时间范围。</EmptyDescription></EmptyHeader></Empty>}
        </div>
        <div className="flex flex-col gap-3 border-t px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-xs text-muted-foreground">第 {currentPage} / {pageCount} 页 · 每页 {PAGE_SIZE} 条</p>
          <div className="flex gap-2"><Button variant="outline" size="sm" disabled={currentPage <= 1} onClick={() => setPage(currentPage - 1)}><ChevronLeft />上一页</Button><Button variant="outline" size="sm" disabled={currentPage >= pageCount} onClick={() => setPage(currentPage + 1)}>下一页<ChevronRight /></Button></div>
        </div>
      </Card>
      <TradeDetailDialog record={selected} onClose={() => setSelected(null)} />
    </div>
  )
}
