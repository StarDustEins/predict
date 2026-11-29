import { useMemo, useState } from "react"
import { useMutation, useQueryClient } from "@tanstack/react-query"
import { Activity, Layers3, Search, Settings2 } from "lucide-react"
import { toast } from "sonner"
import { useApi } from "@/contexts/api-context"
import { useReport, useStatus, useStrategies } from "@/hooks/queries"
import { metricsFor } from "@/lib/metrics"
import type { Strategy } from "@/types/api"
import { formatFullTime, formatUsdc } from "@/lib/format"
import { PageHeader } from "@/components/page-header"
import { PageSkeleton, QueryError } from "@/components/query-state"
import { StrategyConfigSheet } from "@/components/strategies/strategy-config-sheet"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Switch } from "@/components/ui/switch"
import { Separator } from "@/components/ui/separator"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"

export function StrategiesPage() {
  const { client } = useApi()
  const queryClient = useQueryClient()
  const strategiesQuery = useStrategies()
  const statusQuery = useStatus()
  const report = useReport(30)
  const [selected, setSelected] = useState<Strategy | null>(null)
  const [query, setQuery] = useState("")

  const toggle = useMutation({
    mutationFn: ({ strategy, enabled }: { strategy: Strategy; enabled: boolean }) => client.patchStrategy(strategy.strategy_id, {
      enabled,
      reason: `Predict Console ${enabled ? "启用" : "停用"} ${strategy.symbol} 新开仓`,
    }),
    onSuccess: async (_data, variables) => {
      toast.success(`${variables.strategy.symbol} 已${variables.enabled ? "启用" : "停用"}`, { description: "配置已持久化并立即热加载。" })
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["strategies"] }),
        queryClient.invalidateQueries({ queryKey: ["status"] }),
        queryClient.invalidateQueries({ queryKey: ["params"] }),
      ])
    },
    onError: (error) => toast.error("策略开关更新失败", { description: error.message }),
  })

  const strategies = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return (strategiesQuery.data?.strategies ?? []).filter((strategy) =>
      !needle || `${strategy.symbol} ${strategy.strategy_id}`.toLowerCase().includes(needle),
    )
  }, [strategiesQuery.data, query])
  const all = strategiesQuery.data?.strategies ?? []
  const livePnl = metricsFor(report.records.filter((record) => record.environment === "live")).pnl
  const shadowPnl = metricsFor(report.records.filter((record) => record.environment === "shadow")).pnl

  if (strategiesQuery.isLoading && !strategiesQuery.data) return <PageSkeleton />
  if (strategiesQuery.isError && !strategiesQuery.data) return <QueryError error={strategiesQuery.error} retry={() => void strategiesQuery.refetch()} />

  return (
    <div className="space-y-6">
      <PageHeader title="策略配置" description="按标的独立管理开关、注额、EV 与盘口阈值。策略覆盖 > 全局覆盖 > Profile 默认，所有变更立即热加载。" actions={<div className="relative"><Search className="pointer-events-none absolute left-3 top-3 size-4 text-muted-foreground" /><Input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="搜索策略或标的" aria-label="搜索策略" className="h-10 w-full pl-9 sm:w-64" /></div>} />

      <section aria-label="策略汇总" className="grid gap-4 sm:grid-cols-3">
        <Card><CardContent className="p-5"><p className="text-xs text-muted-foreground">运行策略</p><p className="mt-2 text-3xl font-semibold">{all.length}</p><p className="mt-1 text-xs text-muted-foreground">服务发现的可配置标的</p></CardContent></Card>
        <Card><CardContent className="p-5"><p className="text-xs text-muted-foreground">允许新开仓</p><p className="mt-2 text-3xl font-semibold">{all.filter((strategy) => strategy.enabled).length}</p><p className="mt-1 text-xs text-muted-foreground">其余策略仅保留管理、结算与只读能力</p></CardContent></Card>
        <Card><CardContent className="p-5"><p className="text-xs text-muted-foreground">近 30 天盈亏（分离口径）</p><p className="mt-2 text-lg font-semibold"><span className="text-success-text">实盘 {formatUsdc(livePnl, 2, true)}</span></p><p className="mt-1 text-xs text-muted-foreground">影子 {formatUsdc(shadowPnl, 2, true)}</p></CardContent></Card>
      </section>

      <div className="grid gap-4 xl:grid-cols-2">
        {strategies.map((strategy) => {
          const rows = report.records.filter((record) => record.symbol === strategy.symbol)
          const live = metricsFor(rows.filter((record) => record.environment === "live"))
          const shadow = metricsFor(rows.filter((record) => record.environment === "shadow"))
          const pending = toggle.isPending && toggle.variables?.strategy.strategy_id === strategy.strategy_id
          return (
            <Card key={strategy.strategy_id} className="gap-0 py-0">
              <CardHeader className="flex flex-row items-start justify-between gap-4 px-5 py-5">
                <div><div className="flex items-center gap-2"><CardTitle className="text-lg">{strategy.symbol}</CardTitle><Badge variant={strategy.enabled ? "default" : "secondary"}>{strategy.enabled ? "运行中" : "已停用"}</Badge></div><CardDescription className="mt-1.5 font-mono text-xs">{strategy.strategy_id}</CardDescription></div>
                <div className="flex items-center gap-2"><span className="text-xs text-muted-foreground">新开仓</span><Switch checked={strategy.enabled} onCheckedChange={(enabled) => toggle.mutate({ strategy, enabled })} disabled={pending} aria-label={`${strategy.enabled ? "停用" : "启用"} ${strategy.symbol} 策略`} /></div>
              </CardHeader>
              <CardContent className="px-5 pb-5">
                <div className="flex flex-wrap gap-1.5">
                  {strategy.capabilities.preopen && <Badge variant="outline">PreOpen</Badge>}
                  {strategy.capabilities.inplay_shadow && <Badge variant="outline">InPlay Shadow</Badge>}
                  {strategy.capabilities.maker_shadow && <Badge variant="outline">Maker Shadow</Badge>}
                  {strategy.params.sizing_mode && <Badge variant="outline">{strategy.params.sizing_mode}</Badge>}
                </div>
                <div className="mt-5 grid grid-cols-3 gap-3 rounded-lg border bg-muted/25 p-4">
                  <div><p className="text-[11px] text-muted-foreground">基准注额</p><p className="numeric mt-1 text-sm font-semibold">{formatUsdc(strategy.params.stake_usdc)}</p></div>
                  <div><p className="text-[11px] text-muted-foreground">最低 EV</p><p className="numeric mt-1 text-sm font-semibold">{strategy.params.min_ev === null ? "—" : `${(strategy.params.min_ev * 100).toFixed(2)}%`}</p></div>
                  <div><p className="text-[11px] text-muted-foreground">Ask 区间</p><p className="numeric mt-1 text-sm font-semibold">{strategy.params.min_ask ?? "—"}–{strategy.params.max_ask ?? "—"}</p></div>
                </div>
                <div className="mt-4 grid grid-cols-2 gap-4">
                  <div className="rounded-lg border p-3"><div className="flex items-center gap-1.5 text-xs text-muted-foreground"><Activity className="size-3.5" />近 30 天实盘</div><p className={`numeric mt-2 text-lg font-semibold ${live.pnl > 0 ? "text-success-text" : live.pnl < 0 ? "text-negative" : ""}`}>{formatUsdc(live.pnl, 4, true)}</p><p className="mt-1 text-[11px] text-muted-foreground">{live.fills} 笔成交 · {live.wins} 胜 / {live.losses} 负</p></div>
                  <div className="rounded-lg border p-3"><div className="flex items-center gap-1.5 text-xs text-muted-foreground"><Layers3 className="size-3.5" />近 30 天影子</div><p className={`numeric mt-2 text-lg font-semibold ${shadow.pnl > 0 ? "text-success-text" : shadow.pnl < 0 ? "text-negative" : ""}`}>{formatUsdc(shadow.pnl, 4, true)}</p><p className="mt-1 text-[11px] text-muted-foreground">{shadow.fills} 笔成交 · {shadow.wins} 胜 / {shadow.losses} 负</p></div>
                </div>
              </CardContent>
              <Separator />
              <CardFooter className="flex items-center justify-between px-5 py-4"><p className="text-xs text-muted-foreground">{Object.keys(strategy.overrides).length} 项策略覆盖</p><Button variant="outline" size="sm" onClick={() => setSelected(strategy)}><Settings2 />调整参数</Button></CardFooter>
            </Card>
          )
        })}
      </div>
      {!strategies.length && <Empty className="min-h-64 bg-card"><EmptyHeader><EmptyTitle>没有匹配策略</EmptyTitle><EmptyDescription>清除搜索词后查看全部策略。</EmptyDescription></EmptyHeader></Empty>}
      <p className="text-xs text-muted-foreground">状态更新：{formatFullTime(statusQuery.data?.updated_at)} · 配置变更会写入 runtime_config_history.jsonl。</p>
      <StrategyConfigSheet key={selected?.strategy_id ?? "closed"} strategy={selected} onClose={() => setSelected(null)} />
    </div>
  )
}
