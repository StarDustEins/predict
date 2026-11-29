import { Area, AreaChart, CartesianGrid, ReferenceLine, XAxis, YAxis } from "recharts"
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { ChartNoAxesCombined } from "lucide-react"
import type { EquityPoint } from "@/lib/metrics"
import { formatAxisTime, formatFullTime, formatNumber, formatUsdc } from "@/lib/format"
import { ChartCard } from "./chart-card"

const config = {
  cumulative: { label: "累计净盈亏", color: "var(--chart-1)" },
} satisfies ChartConfig

export function EquityChart({ points }: { points: EquityPoint[] }) {
  const table = (
    <Table>
      <TableHeader><TableRow><TableHead>时间（UTC+8）</TableHead><TableHead>标的 / 策略</TableHead><TableHead className="text-right">单笔盈亏</TableHead><TableHead className="text-right">累计盈亏</TableHead></TableRow></TableHeader>
      <TableBody>{points.map((point) => (
        <TableRow key={point.record.key}>
          <TableCell>{formatFullTime(point.ts)}</TableCell>
          <TableCell>{point.record.symbol} · {point.record.strategy}</TableCell>
          <TableCell className="numeric text-right">{formatUsdc(point.pnl, 4, true)}</TableCell>
          <TableCell className="numeric text-right font-medium">{formatUsdc(point.cumulative, 4, true)}</TableCell>
        </TableRow>
      ))}</TableBody>
    </Table>
  )
  return (
    <ChartCard title="累计已实现盈亏" description="按订单时间累加账本净 PnL；未成交与未结算记录不产生收益。" label="累计已实现盈亏面积折线图" chart={points.length ? (
      <ChartContainer config={config} className="aspect-auto h-[300px] w-full">
        <AreaChart data={points} margin={{ top: 16, right: 18, bottom: 4, left: 4 }} accessibilityLayer>
          <defs>
            <linearGradient id="equity-fill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--chart-1)" stopOpacity={0.18} />
              <stop offset="100%" stopColor="var(--chart-1)" stopOpacity={0.02} />
            </linearGradient>
          </defs>
          <CartesianGrid vertical={false} stroke="var(--grid-line)" strokeWidth={1} />
          <XAxis dataKey="ts" type="number" domain={["dataMin", "dataMax"]} tickFormatter={formatAxisTime} tickLine={false} axisLine={false} minTickGap={48} dy={8} />
          <YAxis tickFormatter={(value: number) => formatNumber(value, Math.abs(value) < 10 ? 1 : 0)} tickLine={false} axisLine={false} width={58} />
          <ReferenceLine y={0} stroke="var(--muted-foreground)" strokeWidth={1} />
          <ChartTooltip
            cursor={{ stroke: "var(--muted-foreground)", strokeWidth: 1 }}
            content={<ChartTooltipContent indicator="line" labelFormatter={(_, payload) => {
              const point = payload[0]?.payload as EquityPoint | undefined
              return point ? `${formatFullTime(point.ts)} · ${point.record.symbol}` : ""
            }} formatter={(value) => [formatUsdc(Number(value), 4, true), "累计净盈亏"]} />}
          />
          <Area type="monotone" dataKey="cumulative" stroke="var(--chart-1)" strokeWidth={2} fill="url(#equity-fill)" dot={points.length === 1 ? { r: 4, fill: "var(--chart-1)", strokeWidth: 2, stroke: "var(--surface)" } : false} activeDot={{ r: 5, strokeWidth: 2, stroke: "var(--surface)" }} isAnimationActive={false} />
        </AreaChart>
      </ChartContainer>
    ) : <ChartEmpty text="当前筛选范围内没有带已实现盈亏的成交记录。" />} table={table} />
  )
}

export function ChartEmpty({ text }: { text: string }) {
  return (
    <Empty className="h-[300px] border-0">
      <EmptyHeader><EmptyMedia variant="icon"><ChartNoAxesCombined /></EmptyMedia><EmptyTitle>暂无可绘制数据</EmptyTitle><EmptyDescription>{text}</EmptyDescription></EmptyHeader>
    </Empty>
  )
}
