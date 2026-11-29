import { Copy, ShieldCheck } from "lucide-react"
import { toast } from "sonner"
import type { TradeRecord } from "@/types/api"
import { formatFullTime, formatPercent, formatPrice, formatUsdc } from "@/lib/format"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Separator } from "@/components/ui/separator"
import { TradeStatusBadge } from "./trade-status-badge"

function Detail({ label, value, mono = false }: { label: string; value: React.ReactNode; mono?: boolean }) {
  return <div className="min-w-0"><dt className="text-xs text-muted-foreground">{label}</dt><dd className={`mt-1 break-words text-sm font-medium ${mono ? "font-mono text-xs" : ""}`}>{value ?? "—"}</dd></div>
}

export function TradeDetailDialog({ record, onClose }: { record: TradeRecord | null; onClose: () => void }) {
  async function copyId() {
    if (!record) return
    try {
      await navigator.clipboard.writeText(record.id)
      toast.success("订单标识已复制")
    } catch {
      toast.error("浏览器未允许复制，请手动选择订单标识")
    }
  }

  return (
    <Dialog open={record !== null} onOpenChange={(open) => { if (!open) onClose() }}>
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-3xl">
        {record && <>
          <DialogHeader>
            <div className="flex flex-wrap items-center gap-2">
              <DialogTitle>订单详情</DialogTitle>
              <Badge variant={record.environment === "live" ? "default" : "secondary"}>{record.environment === "live" ? "实盘" : "影子"}</Badge>
              <TradeStatusBadge record={record} />
            </div>
            <DialogDescription>{record.strategy} · {record.execution} · {record.symbol} / 5 分钟窗口</DialogDescription>
          </DialogHeader>
          <div className="rounded-lg border bg-muted/30 p-3">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0"><p className="text-xs text-muted-foreground">市场窗口标识（slug）</p><code className="mt-1 block break-all text-xs">{record.id}</code></div>
              <Button variant="ghost" size="icon" className="size-9 shrink-0" onClick={copyId} aria-label="复制订单标识"><Copy /></Button>
            </div>
          </div>
          <dl className="grid grid-cols-2 gap-x-6 gap-y-5 sm:grid-cols-3">
            <Detail label="下单 / 触发时间" value={formatFullTime(record.created)} />
            <Detail label="结算时间" value={formatFullTime(record.settled)} />
            <Detail label="窗口起止" value={`${formatFullTime(record.windowStart)} — ${formatFullTime(record.windowEnd)}`} />
            <Detail label="标的与方向" value={`${record.symbol} · ${record.side === "YES" ? "YES / 看涨" : record.side === "NO" ? "NO / 看跌" : record.side}`} />
            <Detail label="策略与执行" value={`${record.strategy} · ${record.execution}`} />
            <Detail label="版本 / Profile" value={record.version} />
            <Detail label="模型版本 / Maker 档位" value={record.model} mono />
            <Detail label="实际成交价" value={formatPrice(record.price)} />
            <Detail label="最高限价 / Ask" value={formatPrice(record.limitPrice)} />
            <Detail label="实际 / 名义投入" value={formatUsdc(record.stake, 4)} />
            <Detail label="请求金额" value={formatUsdc(record.requested, 4)} />
            <Detail label="成交份额" value={record.shares ?? "—"} />
            <Detail label="方向概率 / 公平价" value={formatPercent(record.probability, 2)} />
            <Detail label="预期 EV" value={formatPercent(record.ev, 3)} />
            <Detail label="费率" value={formatPercent(record.feeRate, 3)} />
            <Detail label="净已实现盈亏" value={<span className={record.pnl && record.pnl > 0 ? "text-success-text" : record.pnl && record.pnl < 0 ? "text-negative" : ""}>{record.filled && record.pnl !== null ? formatUsdc(record.pnl, 4, true) : "—"}</span>} />
            <Detail label="赎回状态" value={record.redeem} />
            <Detail label="补充信息" value={record.detail} />
          </dl>
          <Separator />
          <p className="flex items-start gap-2 text-xs leading-5 text-muted-foreground"><ShieldCheck className="mt-0.5 size-4 shrink-0" />数据来自 /report/data 脱敏接口，不展示 condition ID、token ID、交易所订单 ID、trade ID、交易哈希或原始执行响应。</p>
        </>}
      </DialogContent>
    </Dialog>
  )
}
