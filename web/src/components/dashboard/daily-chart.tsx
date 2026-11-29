import { Bar, BarChart, CartesianGrid, Cell, Rectangle, ReferenceLine, XAxis, YAxis } from "recharts"
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import type { DailyMetric } from "@/lib/metrics"
import { formatNumber, formatUsdc } from "@/lib/format"
import { ChartCard } from "./chart-card"
import { ChartEmpty } from "./equity-chart"

const config = {
  pnl: { label: "每日净盈亏", color: "var(--chart-1)" },
} satisfies ChartConfig

interface PnlBarProps {
  x?: number
  y?: number
  width?: number
  height?: number
  fill?: string
  payload?: DailyMetric
}

function PnlBar({ x = 0, y = 0, width = 0, height = 0, fill, payload }: PnlBarProps) {
  return <Rectangle x={x} y={y} width={width} height={height} fill={fill} radius={payload && payload.pnl < 0 ? [0, 0, 4, 4] : [4, 4, 0, 0]} />
}

export function DailyChart({ rows }: { rows: DailyMetric[] }) {
  const table = (
    <Table>
      <TableHeader><TableRow><TableHead>日期（UTC+8）</TableHead><TableHead className="text-right">成交 / 尝试</TableHead><TableHead className="text-right">胜 / 负</TableHead><TableHead className="text-right">投入</TableHead><TableHead className="text-right">净盈亏</TableHead></TableRow></TableHeader>
      <TableBody>{rows.map((row) => <TableRow key={row.day}><TableCell>{row.day}</TableCell><TableCell className="numeric text-right">{row.fills} / {row.attempts}</TableCell><TableCell className="numeric text-right">{row.wins} / {row.losses}</TableCell><TableCell className="numeric text-right">{formatUsdc(row.stake)}</TableCell><TableCell className="numeric text-right">{formatUsdc(row.pnl, 4, true)}</TableCell></TableRow>)}</TableBody>
    </Table>
  )
  return (
    <ChartCard title="每日净盈亏" description="按下单时间归入 UTC+8 自然日；正负值围绕同一零轴比较。" label="每日净盈亏柱状图" chart={rows.length ? (
      <ChartContainer config={config} className="aspect-auto h-[300px] w-full">
        <BarChart data={rows} margin={{ top: 16, right: 18, bottom: 4, left: 4 }} accessibilityLayer>
          <CartesianGrid vertical={false} stroke="var(--grid-line)" strokeWidth={1} />
          <XAxis dataKey="day" tickFormatter={(day: string) => day.slice(5).replace("-", "/")} tickLine={false} axisLine={false} dy={8} minTickGap={20} />
          <YAxis tickFormatter={(value: number) => formatNumber(value, Math.abs(value) < 10 ? 1 : 0)} tickLine={false} axisLine={false} width={58} />
          <ReferenceLine y={0} stroke="var(--muted-foreground)" strokeWidth={1} />
          <ChartTooltip cursor={{ fill: "var(--muted)", fillOpacity: 0.45 }} content={<ChartTooltipContent labelFormatter={(day) => `${day} · UTC+8`} formatter={(value) => [formatUsdc(Number(value), 4, true), "净盈亏"]} />} />
          <Bar dataKey="pnl" shape={PnlBar} maxBarSize={24} isAnimationActive={false}>
            {rows.map((row) => <Cell key={row.day} fill={row.pnl >= 0 ? "var(--success)" : "var(--negative)"} />)}
          </Bar>
        </BarChart>
      </ChartContainer>
    ) : <ChartEmpty text="当前筛选范围内没有订单记录。" />} table={table} />
  )
}
