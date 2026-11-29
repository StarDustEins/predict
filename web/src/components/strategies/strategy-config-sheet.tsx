import { useMemo, useState, type FormEvent } from "react"
import { RotateCcw, Save, ShieldCheck } from "lucide-react"
import { useMutation, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { useApi } from "@/contexts/api-context"
import { useParams } from "@/hooks/queries"
import type { Strategy, StrategyPatch } from "@/types/api"
import { formatPercent, formatUsdc } from "@/lib/format"
import { Sheet, SheetContent, SheetDescription, SheetFooter, SheetHeader, SheetTitle } from "@/components/ui/sheet"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import { Switch } from "@/components/ui/switch"
import { Badge } from "@/components/ui/badge"
import { Separator } from "@/components/ui/separator"
import { Alert, AlertDescription } from "@/components/ui/alert"
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription,
  AlertDialogFooter, AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog"

const fields: Array<{ name: "min_ev" | "min_ask" | "max_ask" | "max_spread" | "tick_buffer" | "tilt_weight" | "max_vol_shock" | "stake_usdc" | "max_order_usdc"; label: string; percent?: boolean; price?: boolean; usdc?: boolean }> = [
  { name: "min_ev", label: "最低净期望 EV", percent: true },
  { name: "min_ask", label: "最低买入 Ask", price: true },
  { name: "max_ask", label: "最高买入 Ask", price: true },
  { name: "max_spread", label: "最大盘口价差" },
  { name: "tick_buffer", label: "FAK 滑点缓冲" },
  { name: "tilt_weight", label: "Alpha Tilt 权重" },
  { name: "max_vol_shock", label: "波动冲击熔断上限" },
  { name: "stake_usdc", label: "基准单笔金额", usdc: true },
  { name: "max_order_usdc", label: "单笔硬上限", usdc: true },
]

type FormValues = Record<string, string | boolean>

function initialValues(strategy: Strategy): FormValues {
  return {
    ...Object.fromEntries(fields.map(({ name }) => [name, strategy.params[name]?.toString() ?? ""])),
    allow_contrarian: Boolean(strategy.params.allow_contrarian),
    enabled: strategy.enabled,
  }
}

export function StrategyConfigSheet({ strategy, onClose }: { strategy: Strategy | null; onClose: () => void }) {
  const { client } = useApi()
  const queryClient = useQueryClient()
  const paramsQuery = useParams()
  const [values, setValues] = useState<FormValues>(() => strategy ? initialValues(strategy) : {})
  const [reason, setReason] = useState("Predict Console 策略参数调整")
  const [validation, setValidation] = useState("")

  const changed = useMemo(() => {
    if (!strategy) return []
    const initial = initialValues(strategy)
    return Object.keys(values).filter((key) => String(values[key]) !== String(initial[key]))
  }, [strategy, values])

  const save = useMutation({
    mutationFn: (patch: StrategyPatch) => client.patchStrategy(strategy!.strategy_id, patch),
    onSuccess: async () => {
      toast.success(`${strategy?.symbol} 策略配置已热更新`)
      await queryClient.invalidateQueries({ queryKey: ["strategies"] })
      await queryClient.invalidateQueries({ queryKey: ["params"] })
      onClose()
    },
    onError: (error) => toast.error("策略配置保存失败", { description: error.message }),
  })

  const reset = useMutation({
    mutationFn: () => client.clearStrategy(strategy!.strategy_id, "Predict Console 恢复策略默认配置"),
    onSuccess: async () => {
      toast.success(`${strategy?.symbol} 已恢复 Profile 默认配置`)
      await queryClient.invalidateQueries({ queryKey: ["strategies"] })
      onClose()
    },
    onError: (error) => toast.error("恢复默认失败", { description: error.message }),
  })

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!strategy || !changed.length) return
    const patch: StrategyPatch = { reason: reason.trim() || "Predict Console 策略参数调整" }
    for (const key of changed) {
      const raw = values[key]
      if (key === "allow_contrarian" || key === "enabled") {
        Object.assign(patch, { [key]: Boolean(raw) })
        continue
      }
      const value = Number(raw)
      const spec = paramsQuery.data?.specs[key]
      if (String(raw).trim() === "" || !Number.isFinite(value)) {
        setValidation(`${fields.find((field) => field.name === key)?.label ?? key} 不能为空且必须是数字。`)
        return
      }
      if (spec?.min !== null && spec?.min !== undefined && value < spec.min) {
        setValidation(`${key} 不能低于 ${spec.min}。`)
        return
      }
      if (spec?.max !== null && spec?.max !== undefined && value > spec.max) {
        setValidation(`${key} 不能超过 ${spec.max}。`)
        return
      }
      Object.assign(patch, { [key]: value })
    }
    const minAsk = Number(values.min_ask)
    const maxAsk = Number(values.max_ask)
    if (minAsk >= maxAsk) {
      setValidation("最低买入 Ask 必须小于最高买入 Ask。")
      return
    }
    setValidation("")
    save.mutate(patch)
  }

  return (
    <Sheet open={strategy !== null} onOpenChange={(open) => { if (!open) onClose() }}>
      <SheetContent className="w-full overflow-y-auto sm:max-w-xl">
        {strategy && <>
          <SheetHeader className="border-b">
            <div className="flex items-center gap-2"><SheetTitle>{strategy.symbol} 策略配置</SheetTitle><Badge variant="outline">{strategy.strategy_id}</Badge></div>
            <SheetDescription>策略覆盖优先于全局覆盖与 Profile 默认；保存后立即热加载，并记录审计原因。</SheetDescription>
          </SheetHeader>
          <form onSubmit={submit} className="flex flex-1 flex-col">
            <div className="flex-1 space-y-6 p-5">
              <div className="flex items-center justify-between rounded-lg border bg-muted/30 p-4">
                <div><Label htmlFor="strategy-enabled" className="text-sm">允许该策略新开仓</Label><p className="mt-1 text-xs leading-5 text-muted-foreground">关闭不影响已有仓位、结算与赎回。</p></div>
                <Switch id="strategy-enabled" checked={Boolean(values.enabled)} onCheckedChange={(enabled) => setValues((current) => ({ ...current, enabled }))} />
              </div>
              <div className="grid gap-5 sm:grid-cols-2">
                {fields.map((field) => {
                  const spec = paramsQuery.data?.specs[field.name]
                  const overridden = strategy.overrides[field.name] !== undefined
                  return <div className="space-y-2" key={field.name}>
                    <div className="flex items-center justify-between gap-2"><Label htmlFor={`strategy-${field.name}`}>{field.label}</Label>{overridden && <Badge variant="secondary" className="text-[10px]">已覆盖</Badge>}</div>
                    <Input id={`strategy-${field.name}`} type="number" step="any" min={spec?.min ?? undefined} max={spec?.max ?? undefined} value={String(values[field.name] ?? "")} onChange={(event) => setValues((current) => ({ ...current, [field.name]: event.target.value }))} />
                    <p className="text-[11px] leading-4 text-muted-foreground">{field.percent ? `当前 ${values[field.name] === "" ? "—" : formatPercent(Number(values[field.name]), 2)}` : field.usdc ? `当前 ${values[field.name] === "" ? "—" : formatUsdc(Number(values[field.name]))}` : field.price ? "有效概率价格区间" : spec?.description ?? "策略级热更新参数"}{spec?.min !== null && spec?.min !== undefined ? ` · ${spec.min}–${spec.max}` : ""}</p>
                  </div>
                })}
              </div>
              <div className="flex items-center justify-between rounded-lg border p-4">
                <div><Label htmlFor="allow-contrarian">允许逆先验开仓</Label><p className="mt-1 text-xs text-muted-foreground">仅在策略支持的中低价区间生效。</p></div>
                <Switch id="allow-contrarian" checked={Boolean(values.allow_contrarian)} onCheckedChange={(checked) => setValues((current) => ({ ...current, allow_contrarian: checked }))} />
              </div>
              <Separator />
              <div className="space-y-2"><Label htmlFor="strategy-reason">审计原因</Label><Textarea id="strategy-reason" value={reason} onChange={(event) => setReason(event.target.value)} rows={2} /></div>
              <Alert><ShieldCheck className="size-4" /><AlertDescription className="text-xs leading-5">后端会再次执行安全边界与跨字段校验。此页面只提交发生变化的字段，不会写入其他运行参数。</AlertDescription></Alert>
              {validation && <p role="alert" className="text-sm text-destructive">{validation}</p>}
              {save.isError && <p role="alert" className="text-sm text-destructive">{save.error.message}</p>}
            </div>
            <SheetFooter className="border-t bg-background">
              <div className="flex w-full flex-col-reverse gap-2 sm:flex-row sm:items-center">
                <AlertDialog>
                  <AlertDialogTrigger render={<Button type="button" variant="outline" disabled={!Object.keys(strategy.overrides).length || reset.isPending} />}><RotateCcw />恢复默认</AlertDialogTrigger>
                  <AlertDialogContent><AlertDialogHeader><AlertDialogTitle>清除 {strategy.symbol} 的全部策略覆盖？</AlertDialogTitle><AlertDialogDescription>该策略将恢复 Profile 默认值；全局动态参数不受影响。操作会写入审计历史。</AlertDialogDescription></AlertDialogHeader><AlertDialogFooter><AlertDialogCancel>取消</AlertDialogCancel><AlertDialogAction onClick={() => reset.mutate()}>确认恢复默认</AlertDialogAction></AlertDialogFooter></AlertDialogContent>
                </AlertDialog>
                <div className="flex flex-1 gap-2 sm:justify-end"><Button type="button" variant="ghost" onClick={onClose}>取消</Button><Button type="submit" disabled={!changed.length || save.isPending}>{save.isPending ? "保存中…" : <><Save />保存 {changed.length} 项修改</>}</Button></div>
              </div>
            </SheetFooter>
          </form>
        </>}
      </SheetContent>
    </Sheet>
  )
}
