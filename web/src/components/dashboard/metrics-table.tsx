import { groupMetrics } from "@/lib/metrics"
import type { TradeRecord } from "@/types/api"
import { formatPercent, formatUsdc } from "@/lib/format"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"

export function MetricsTable({ records, groupBy }: { records: TradeRecord[]; groupBy: "symbol" | "version" | "strategy" }) {
  const rows = groupMetrics(records, groupBy)
  if (!rows.length) return <Empty className="min-h-48 border-0"><EmptyHeader><EmptyTitle>暂无统计记录</EmptyTitle><EmptyDescription>调整环境、标的或执行方式筛选。</EmptyDescription></EmptyHeader></Empty>
  return (
    <Table>
      <TableHeader><TableRow>
        <TableHead>{groupBy === "symbol" ? "标的" : groupBy === "version" ? "策略 / 版本" : "策略"}</TableHead>
        <TableHead className="text-right">成交 / 尝试</TableHead>
        <TableHead className="text-right">已结算胜率</TableHead>
        <TableHead className="text-right">投入回报</TableHead>
        <TableHead className="text-right">净盈亏</TableHead>
      </TableRow></TableHeader>
      <TableBody>{rows.map(({ name, metrics }) => (
        <TableRow key={name}>
          <TableCell className="max-w-[220px] truncate font-medium" title={name}>{name}</TableCell>
          <TableCell className="numeric whitespace-nowrap text-right">{metrics.fills} / {metrics.attempts}</TableCell>
          <TableCell className="numeric whitespace-nowrap text-right">{formatPercent(metrics.winRate)}<span className="block text-[11px] text-muted-foreground">{metrics.wins} 胜 / {metrics.losses} 负{metrics.pending ? ` · ${metrics.pending} 待结` : ""}</span></TableCell>
          <TableCell className="numeric whitespace-nowrap text-right">{formatPercent(metrics.roi, 2, true)}</TableCell>
          <TableCell className={`numeric whitespace-nowrap text-right font-medium ${metrics.pnl > 0 ? "text-success-text" : metrics.pnl < 0 ? "text-negative" : ""}`}>{formatUsdc(metrics.pnl, 4, true)}</TableCell>
        </TableRow>
      ))}</TableBody>
    </Table>
  )
}
