import { useMemo, useState, type FormEvent } from "react"
import { useMutation, useQueryClient } from "@tanstack/react-query"
import { Bell, Gauge, RotateCcw, Save, ShieldAlert, SlidersHorizontal, TimerReset } from "lucide-react"
import { toast } from "sonner"
import { useApi } from "@/contexts/api-context"
import { useParams, useStatus } from "@/hooks/queries"
import type { ParamSpec, ParamsResponse, ParamValue } from "@/types/api"
import { formatFullTime } from "@/lib/format"
import { PageHeader } from "@/components/page-header"
import { PageSkeleton, QueryError } from "@/components/query-state"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription,
  AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from "@/components/ui/alert-dialog"

const groups = [
  { id: "signal", label: "信号与盘口", description: "EV、价格区间、Alpha Tilt 与跨资产约束", icon: SlidersHorizontal, names: ["min_ev", "min_ask", "max_ask", "max_spread", "max_vol_shock", "tilt_weight", "allow_contrarian", "btc_opp_mult"] },
  { id: "timing", label: "扫描与执行", description: "开盘前扫描时序、连续确认与 FAK 价格保护", icon: TimerReset, names: ["trigger_secs", "early_confirm_cutoff_secs", "scan_interval_secs", "confirm_scans", "instant_ev", "tick_buffer"] },
  { id: "sizing", label: "仓位管理", description: "基准注额、动态倍数与账户敞口上限", icon: Gauge, names: ["stake_usdc", "min_stake_mult", "max_stake_mult", "max_order_usdc", "max_equity_pct"] },
  { id: "risk", label: "风控熔断", description: "日亏损、回撤、连续亏损与现金缓冲", icon: ShieldAlert, names: ["daily_loss_limit_usdc", "session_drawdown_limit_usdc", "rolling_24h_loss_limit_usdc", "max_consecutive_losses", "max_same_side_losses", "consecutive_loss_cooldown_secs", "min_cash_reserve_usdc"] },
  { id: "operations", label: "运行与通知", description: "新开仓总开关、标的白名单与 Telegram 通知", icon: Bell, names: ["accepting_new", "enabled_symbols", "telegram_include_skips", "telegram_card_refresh_secs"] },
] as const

type FormValues = Record<string, string | boolean>

function initialValues(data: ParamsResponse): FormValues {
  return Object.fromEntries(Object.keys(data.specs).map((name) => {
    const value = data.effective[name]
    if (data.specs[name].kind === "bool") return [name, Boolean(value)]
    if (Array.isArray(value)) return [name, value.join(",")]
    return [name, value === null || value === undefined ? "" : String(value)]
  }))
}

function valueLabel(value: string | boolean, spec: ParamSpec) {
  if (spec.kind === "bool") return value ? "开启" : "关闭"
  if (String(value) === "") return "—"
  return String(value)
}

function ParamsEditor({ data }: { data: ParamsResponse }) {
  const { client } = useApi()
  const queryClient = useQueryClient()
  const [values, setValues] = useState<FormValues>(() => initialValues(data))
  const [group, setGroup] = useState<string>("signal")
  const [reason, setReason] = useState("Predict Console 全局参数调整")
  const [validation, setValidation] = useState("")
  const [resetName, setResetName] = useState<string | null>(null)
  const initial = useMemo(() => initialValues(data), [data])
  const changed = Object.keys(values).filter((name) => String(values[name]) !== String(initial[name]))
  const activeGroup = groups.find((item) => item.id === group) ?? groups[0]

  const save = useMutation({
    mutationFn: (overrides: Record<string, ParamValue>) => client.patchParams(overrides, reason.trim() || "Predict Console 全局参数调整"),
    onSuccess: async () => {
      toast.success(`已热更新 ${changed.length} 项全局参数`, { description: "安全校验通过，配置已原子落盘。" })
      setValidation("")
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["params"] }),
        queryClient.invalidateQueries({ queryKey: ["strategies"] }),
        queryClient.invalidateQueries({ queryKey: ["status"] }),
      ])
    },
    onError: (error) => toast.error("全局参数保存失败", { description: error.message }),
  })
  const reset = useMutation({
    mutationFn: (name: string) => client.deleteParam(name, `Predict Console 恢复全局参数 ${name} 默认值`),
    onSuccess: async (_result, name) => {
      toast.success(`${name} 已恢复默认值`)
      setResetName(null)
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["params"] }),
        queryClient.invalidateQueries({ queryKey: ["strategies"] }),
        queryClient.invalidateQueries({ queryKey: ["status"] }),
      ])
    },
    onError: (error) => { setResetName(null); toast.error("恢复默认失败", { description: error.message }) },
  })

  function numberValue(name: string, spec: ParamSpec): number {
    const raw = String(values[name]).trim()
    const value = Number(raw)
    if (!raw || !Number.isFinite(value)) throw new Error(`${name} 必须是有效数字。`)
    if (spec.kind === "int" && !Number.isInteger(value)) throw new Error(`${name} 必须是整数。`)
    if (spec.min !== null && value < spec.min) throw new Error(`${name} 不能低于安全下限 ${spec.min}。`)
    if (spec.max !== null && value > spec.max) throw new Error(`${name} 不能超过安全上限 ${spec.max}。`)
    return value
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!changed.length) return
    try {
      const patch: Record<string, ParamValue> = {}
      for (const name of changed) {
        const spec = data.specs[name]
        if (spec.kind === "bool") patch[name] = Boolean(values[name])
        else if (spec.kind === "symbols") patch[name] = String(values[name]).split(",").map((item) => item.trim().toUpperCase()).filter(Boolean)
        else patch[name] = numberValue(name, spec)
      }
      const numeric = (name: string) => Number(values[name])
      if (numeric("min_ask") >= numeric("max_ask")) throw new Error("min_ask 必须小于 max_ask。")
      if (numeric("min_stake_mult") > numeric("max_stake_mult")) throw new Error("min_stake_mult 不能大于 max_stake_mult。")
      if (numeric("early_confirm_cutoff_secs") >= numeric("trigger_secs")) throw new Error("early_confirm_cutoff_secs 必须小于 trigger_secs。")
      setValidation("")
      save.mutate(patch)
    } catch (error) {
      setValidation(error instanceof Error ? error.message : "参数校验失败")
    }
  }

  return (
    <form onSubmit={submit} className="space-y-5">
      <div className="flex flex-col gap-3 rounded-xl border bg-card p-4 md:flex-row md:items-end">
        <div className="flex-1 space-y-2"><Label htmlFor="params-reason">审计原因</Label><Textarea id="params-reason" rows={2} value={reason} onChange={(event) => setReason(event.target.value)} placeholder="说明本次调整原因，写入 runtime_config_history.jsonl" /></div>
        <Button type="submit" className="md:mb-0.5" disabled={!changed.length || save.isPending}><Save />{save.isPending ? "正在保存…" : `保存修改${changed.length ? ` (${changed.length})` : ""}`}</Button>
      </div>
      {changed.length > 0 && <Alert><SlidersHorizontal className="size-4" /><AlertTitle>有 {changed.length} 项未保存修改</AlertTitle><AlertDescription className="text-xs">{changed.join("、")}</AlertDescription></Alert>}
      {validation && <Alert variant="destructive"><ShieldAlert className="size-4" /><AlertTitle>参数校验未通过</AlertTitle><AlertDescription>{validation}</AlertDescription></Alert>}
      {save.isError && <Alert variant="destructive"><ShieldAlert className="size-4" /><AlertTitle>FastAPI 拒绝了本次修改</AlertTitle><AlertDescription>{save.error.message}</AlertDescription></Alert>}

      <Card className="gap-0 py-0">
        <CardHeader className="border-b px-5 py-5">
          <Select value={group} onValueChange={(value) => { if (value !== null) setGroup(value) }}>
            <SelectTrigger className="h-auto w-full border-0 p-0 shadow-none focus:ring-0" aria-label="参数分组">
              <div className="flex items-center gap-3 text-left"><div className="flex size-10 items-center justify-center rounded-lg bg-primary/10 text-primary"><activeGroup.icon className="size-5" /></div><div><SelectValue>{activeGroup.label}</SelectValue><CardDescription className="mt-1">{activeGroup.description}</CardDescription></div></div>
            </SelectTrigger>
            <SelectContent>{groups.map((item) => <SelectItem key={item.id} value={item.id}>{item.label}<span className="ml-2 text-muted-foreground">{item.names.length} 项</span></SelectItem>)}</SelectContent>
          </Select>
        </CardHeader>
        <CardContent className="divide-y p-0">
          {activeGroup.names.filter((name) => data.specs[name]).map((name) => {
            const spec = data.specs[name]
            const overridden = data.overrides[name] !== undefined
            const dirty = changed.includes(name)
            return (
              <div key={name} className="grid gap-4 px-5 py-5 md:grid-cols-[minmax(0,1fr)_minmax(220px,0.65fr)] md:items-center">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2"><Label htmlFor={`param-${name}`} className="font-mono text-sm">{name}</Label>{overridden && <Badge variant="secondary">覆盖默认</Badge>}{dirty && <Badge variant="outline" className="border-primary/40 text-primary">未保存</Badge>}</div>
                  <p className="mt-2 max-w-2xl text-sm leading-6 text-muted-foreground">{spec.description}</p>
                  <p className="mt-1.5 text-xs text-muted-foreground">当前生效：{valueLabel(initial[name], spec)}{spec.min !== null ? ` · 允许 ${spec.min}–${spec.max}` : ""}</p>
                </div>
                <div className="flex items-center gap-2 md:justify-end">
                  {spec.kind === "bool" ? <div className="flex min-h-11 flex-1 items-center justify-between rounded-md border px-3"><span className="text-sm text-muted-foreground">{values[name] ? "已开启" : "已关闭"}</span><Switch id={`param-${name}`} checked={Boolean(values[name])} onCheckedChange={(checked) => setValues((current) => ({ ...current, [name]: checked }))} /></div> : <Input id={`param-${name}`} type={spec.kind === "symbols" ? "text" : "number"} inputMode={spec.kind === "symbols" ? "text" : "decimal"} step={spec.kind === "int" ? 1 : "any"} min={spec.min ?? undefined} max={spec.max ?? undefined} value={String(values[name])} onChange={(event) => setValues((current) => ({ ...current, [name]: event.target.value }))} className="font-mono" placeholder={spec.kind === "symbols" ? "ETH,BTC,SOL" : undefined} />}
                  <Button type="button" variant="ghost" size="icon" className="size-10 shrink-0" disabled={!overridden || reset.isPending} onClick={() => setResetName(name)} aria-label={`恢复 ${name} 默认值`} title={overridden ? "恢复默认" : "当前没有覆盖项"}><RotateCcw /></Button>
                </div>
              </div>
            )
          })}
        </CardContent>
      </Card>

      <AlertDialog open={resetName !== null} onOpenChange={(open) => { if (!open) setResetName(null) }}>
        <AlertDialogContent><AlertDialogHeader><AlertDialogTitle>恢复 {resetName} 的默认值？</AlertDialogTitle><AlertDialogDescription>只会删除这个全局覆盖项，不影响其他参数或策略级覆盖。后端将立即热加载。</AlertDialogDescription></AlertDialogHeader><AlertDialogFooter><AlertDialogCancel>取消</AlertDialogCancel><AlertDialogAction onClick={() => { if (resetName) reset.mutate(resetName) }}>确认恢复默认</AlertDialogAction></AlertDialogFooter></AlertDialogContent>
      </AlertDialog>
    </form>
  )
}

export function ParamsPage() {
  const paramsQuery = useParams()
  const statusQuery = useStatus()
  if (paramsQuery.isLoading && !paramsQuery.data) return <PageSkeleton />
  if (paramsQuery.isError && !paramsQuery.data) return <QueryError error={paramsQuery.error} retry={() => void paramsQuery.refetch()} />
  if (!paramsQuery.data) return null
  const data = paramsQuery.data
  const enabledSymbols = data.effective.enabled_symbols

  return (
    <div className="space-y-6">
      <PageHeader title="全局参数" description="动态参数由 FastAPI 统一校验并热更新；所有策略共享风控约束，策略级覆盖不会绕过全局安全边界。" actions={<Badge variant="outline" className="h-8 px-3">{Object.keys(data.specs).length} 项可热更新参数</Badge>} />
      <Alert variant={statusQuery.data?.accepting_new === false ? "destructive" : "default"}>
        {statusQuery.data?.accepting_new === false ? <ShieldAlert className="size-4" /> : <Gauge className="size-4" />}
        <AlertTitle>{statusQuery.data?.accepting_new === false ? "当前已暂停实盘新开仓" : "运行参数与风控状态"}</AlertTitle>
        <AlertDescription className="mt-1 text-xs leading-5">允许标的：{Array.isArray(enabledSymbols) ? enabledSymbols.join("、") || "无" : String(enabledSymbols ?? "—")} · 配置更新：{formatFullTime(statusQuery.data?.runtime_config?.updated_at)} · 操作人：{statusQuery.data?.runtime_config?.updated_by ?? "—"}</AlertDescription>
      </Alert>
      <ParamsEditor key={JSON.stringify({ effective: data.effective, overrides: data.overrides })} data={data} />
    </div>
  )
}
