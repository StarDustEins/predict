import { CheckCircle2, Clock3, MinusCircle, XCircle } from "lucide-react"
import { tradeStatus } from "@/lib/metrics"
import type { TradeRecord } from "@/types/api"
import { cn } from "@/lib/utils"
import { Badge } from "@/components/ui/badge"

export function TradeStatusBadge({ record }: { record: TradeRecord }) {
  const status = tradeStatus(record)
  const Icon = status.tone === "positive" ? CheckCircle2 : status.tone === "negative" ? XCircle : status.tone === "warning" ? Clock3 : MinusCircle
  return (
    <Badge variant="outline" className={cn(
      "gap-1 whitespace-nowrap font-medium",
      status.tone === "positive" && "border-success/25 bg-success/10 text-success-text",
      status.tone === "negative" && "border-negative/25 bg-negative/10 text-negative",
      status.tone === "warning" && "border-warning/25 bg-warning/10 text-warning",
      status.tone === "muted" && "text-muted-foreground",
    )}><Icon className="size-3" />{status.label}</Badge>
  )
}
