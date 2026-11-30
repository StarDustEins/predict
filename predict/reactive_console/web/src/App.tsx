import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Activity, Bell, RefreshCw, Save, ScrollText } from "lucide-react"
import { toast } from "sonner"
import { api } from "./api"
import { CandleChart } from "./components/CandleChart"
import { Badge } from "./components/ui/badge"
import { Button } from "./components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "./components/ui/card"
import { Input } from "./components/ui/input"
import { Label } from "./components/ui/label"
import { Popover, PopoverContent, PopoverTrigger } from "./components/ui/popover"
import {
  Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
} from "./components/ui/select"
import { Skeleton } from "./components/ui/skeleton"
import { Toaster } from "./components/ui/sonner"
import { Switch } from "./components/ui/switch"
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "./components/ui/table"
import type {
  LogEvent, MarketData, Mode, Notifications, Overview, Stats, Strategy,
} from "./types"

const money = (value: number, sign = true) =>
  `${sign && value >= 0 ? "+" : ""}${value < 0 ? "-" : ""}$${Math.abs(value).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
const percent = (value: number) => `${value >= 0 ? "+" : ""}${(value * 100).toFixed(2)}%`
const utcTime = (timestamp: number, withDate = false) => new Intl.DateTimeFormat("zh-CN", {
  ...(withDate ? { month: "2-digit", day: "2-digit" } : {}),
  hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false, timeZone: "UTC",
}).format(timestamp * 1000)
const windowEpoch = (slug: string) => {
  const value = Number(slug.split("-").pop())
  return Number.isFinite(value) && value > 1_000_000_000 ? value : null
}

const categoryTone: Record<string, string> = {
  Taker: "border-[#60a5fa]/50 text-[#60a5fa]",
  Maker: "border-[#34d399]/50 text-[#34d399]",
  "跳过": "border-[#f59e0b]/50 text-[#f59e0b]",
  "其他": "border-[#a78bfa]/50 text-[#a78bfa]",
}

function statusLabel(strategy: Strategy) {
  if (!strategy.enabled) return "⚪ 停用"
  if (strategy.live) return "🟢 实盘"
  if (!strategy.taker && !strategy.maker) return "🟡 观察"
  return "🔵 模拟"
}

function Kpi({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <div className="px-3 py-2.5 sm:px-4">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className={`numeric mt-0.5 text-lg font-semibold tracking-tight sm:text-xl ${tone ?? ""}`}>{value}</div>
    </div>
  )
}

function StatsGrid({ stats }: { stats: Stats }) {
  return (
    <div className="grid grid-cols-2 overflow-hidden rounded-lg border bg-card sm:grid-cols-3 xl:grid-cols-6 [&>*]:border-b [&>*]:border-r">
      <Kpi label="净 PnL" value={money(stats.pnl_usd)} tone={stats.pnl_usd >= 0 ? "text-primary" : "text-destructive"} />
      <Kpi label="结算" value={String(stats.records)} />
      <Kpi label="胜率" value={stats.records ? `${(stats.win_rate * 100).toFixed(1)}%` : "—"} />
      <Kpi label="投入" value={money(stats.spent_usd, false)} />
      <Kpi label="ROI" value={stats.spent_usd ? percent(stats.roi) : "—"} tone={stats.roi >= 0 ? "text-primary" : "text-destructive"} />
      <Kpi label="最大回撤" value={money(stats.max_drawdown_usd, false)} />
    </div>
  )
}

function MiniStat({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <div className="rounded-md border bg-secondary/30 px-2.5 py-1.5">
      <div className="text-[11px] text-muted-foreground">{label}</div>
      <div className={`numeric text-sm font-semibold ${tone ?? ""}`}>{value}</div>
    </div>
  )
}

function ToggleField({ id, label, checked, onChange }: {
  id: string; label: string; checked: boolean; onChange: (value: boolean) => void
}) {
  return (
    <div className="flex min-h-10 items-center justify-between gap-3 rounded-md border bg-secondary/40 px-3 py-1.5">
      <Label htmlFor={id} className="cursor-pointer text-sm">{label}</Label>
      <Switch id={id} checked={checked} onCheckedChange={onChange} />
    </div>
  )
}

export default function App() {
  const [mode, setMode] = useState<Mode>("paper")
  const [days, setDays] = useState(30)
  const [overview, setOverview] = useState<Overview | null>(null)
  const [selectedName, setSelectedName] = useState("")
  const [draft, setDraft] = useState<Strategy | null>(null)
  const [notifications, setNotifications] = useState<Notifications>({ enabled: true, digest_minutes: 30, no_order: true })
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [savingPush, setSavingPush] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [market, setMarket] = useState<MarketData | null>(null)
  const [marketLoading, setMarketLoading] = useState(false)
  const [interval, setIntervalValue] = useState("5s")
  const [selectedSlug, setSelectedSlug] = useState("")
  const [marketRefresh, setMarketRefresh] = useState(0)
  const [log, setLog] = useState<LogEvent[]>([])
  const [logLoading, setLogLoading] = useState(false)
  const [logRefresh, setLogRefresh] = useState(0)
  const marketRef = useRef<HTMLDivElement>(null)

  const loadOverview = useCallback(async (quiet = false) => {
    if (!quiet) setLoading(true)
    try {
      const data = await api.overview(mode, days)
      setOverview(data)
      setNotifications(data.notifications)
      setSelectedName((current) => data.strategies.some((s) => s.name === current) ? current : data.strategies[0]?.name ?? "")
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "统计加载失败")
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [mode, days])

  useEffect(() => { void loadOverview() }, [loadOverview])

  const selected = useMemo(
    () => overview?.strategies.find((strategy) => strategy.name === selectedName) ?? null,
    [overview, selectedName],
  )
  useEffect(() => { setDraft(selected ? { ...selected } : null) }, [selected])
  useEffect(() => { setSelectedSlug(""); setMarket(null) }, [selectedName, mode])

  useEffect(() => {
    if (!selectedName) return
    let active = true
    setMarketLoading(true)
    api.market(selectedName, mode, interval, selectedSlug || undefined)
      .then((data) => { if (active) { setMarket(data); setSelectedSlug(data.slug ?? "") } })
      .catch((error) => { if (active) toast.error(error instanceof Error ? error.message : "行情加载失败") })
      .finally(() => { if (active) setMarketLoading(false) })
    return () => { active = false }
  }, [selectedName, mode, interval, selectedSlug, marketRefresh])

  useEffect(() => {
    if (!selectedName) return
    let active = true
    setLogLoading(true)
    api.strategyLog(selectedName, mode)
      .then((data) => { if (active) setLog(data.events) })
      .catch((error) => { if (active) toast.error(error instanceof Error ? error.message : "日志加载失败") })
      .finally(() => { if (active) setLogLoading(false) })
    return () => { active = false }
  }, [selectedName, mode, logRefresh])

  const statsByName = useMemo(
    () => new Map(overview?.strategy_stats.map((stats) => [stats.strategy, stats])),
    [overview],
  )
  const selectedStats = selectedName ? statsByName.get(selectedName) : undefined

  async function saveStrategy() {
    if (!overview || !draft) return
    setSaving(true)
    try {
      await api.saveStrategy(overview.fingerprint, draft)
      toast.success("策略已保存，交易服务将在下一轮热加载")
      await loadOverview(true)
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "保存失败")
    } finally {
      setSaving(false)
    }
  }

  async function saveNotifications() {
    if (!overview) return
    setSavingPush(true)
    try {
      await api.saveNotifications(overview.fingerprint, notifications)
      toast.success("推送配置已保存并等待热加载")
      await loadOverview(true)
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "推送配置保存失败")
    } finally {
      setSavingPush(false)
    }
  }

  function refresh() {
    setRefreshing(true)
    setMarketRefresh((value) => value + 1)
    setLogRefresh((value) => value + 1)
    void loadOverview(true)
  }

  function openWindow(slug: string) {
    if (!slug) return
    setSelectedSlug(slug)
    marketRef.current?.scrollIntoView({ behavior: "smooth", block: "start" })
  }

  return (
    <div className="mx-auto max-w-[1600px] px-3 pb-4 sm:px-5 lg:px-7">
      <Toaster theme="dark" position="bottom-right" />
      <header className="sticky top-0 z-40 -mx-3 border-b bg-background/95 px-3 py-2.5 backdrop-blur sm:-mx-5 sm:px-5 lg:-mx-7 lg:px-7">
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
          <div className="flex items-center gap-2.5">
            <span className={`size-2 rounded-full ${overview?.service.running ? "bg-primary" : "bg-destructive"}`} />
            <span className="text-lg font-bold tracking-tight">REACTIVE</span>
            <span className="hidden text-xs text-muted-foreground sm:inline">
              {overview?.service.running ? `交易服务运行中 · PID ${overview.service.pid}` : "交易服务未连接"}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-md border bg-card p-0.5" aria-label="账本">
              {(["paper", "live"] as Mode[]).map((value) => (
                <Button key={value} size="sm" variant={mode === value ? "secondary" : "ghost"}
                  className={`h-7 px-2.5 ${mode === value ? "bg-accent text-primary" : "text-muted-foreground"}`}
                  aria-pressed={mode === value} onClick={() => setMode(value)}>
                  {value === "paper" ? "模拟盘" : "实盘"}
                </Button>
              ))}
            </div>
            <Select value={String(days)} onValueChange={(value) => setDays(Number(value))}>
              <SelectTrigger className="h-8 w-[104px]" aria-label="统计范围"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="7">近 7 天</SelectItem><SelectItem value="30">近 30 天</SelectItem>
                <SelectItem value="90">近 90 天</SelectItem>
              </SelectContent>
            </Select>
            <Button variant="outline" size="icon" className="size-8" onClick={refresh} disabled={refreshing} aria-label="刷新数据">
              <RefreshCw className={refreshing ? "animate-spin" : ""} />
            </Button>
            <Popover>
              <PopoverTrigger asChild>
                <Button variant="outline" size="icon" className="relative size-8" aria-label="推送设置">
                  <Bell />
                  <span className={`absolute right-1 top-1 size-1.5 rounded-full ${notifications.enabled ? "bg-primary" : "bg-muted-foreground/50"}`} />
                </Button>
              </PopoverTrigger>
              <PopoverContent align="end" className="w-72 space-y-3 p-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-sm font-medium"><Bell className="size-4 text-primary" />Telegram 推送</div>
                  <Badge variant={notifications.enabled ? "secondary" : "outline"}>{notifications.enabled ? "已启用" : "已停用"}</Badge>
                </div>
                <div className="flex min-h-9 items-center justify-between gap-3">
                  <Label htmlFor="push-enabled" className="cursor-pointer text-sm">启用推送</Label>
                  <Switch id="push-enabled" checked={notifications.enabled} onCheckedChange={(enabled) => setNotifications((value) => ({ ...value, enabled }))} />
                </div>
                <div className="flex min-h-9 items-center justify-between gap-3">
                  <Label htmlFor="no-order" className="cursor-pointer text-sm">未下单通知</Label>
                  <Switch id="no-order" checked={notifications.no_order} onCheckedChange={(no_order) => setNotifications((value) => ({ ...value, no_order }))} />
                </div>
                <div>
                  <div className="mb-1.5 text-sm text-muted-foreground">摘要频率</div>
                  <div className="flex rounded-md border bg-card p-0.5" role="group" aria-label="摘要频率">
                    {[15, 30, 60].map((minutes) => (
                      <Button key={minutes} size="sm" variant={notifications.digest_minutes === minutes ? "secondary" : "ghost"}
                        className={`h-7 flex-1 px-2 ${notifications.digest_minutes === minutes ? "bg-accent text-primary" : "text-muted-foreground"}`}
                        aria-pressed={notifications.digest_minutes === minutes}
                        onClick={() => setNotifications((value) => ({ ...value, digest_minutes: minutes }))}>
                        {minutes} 分钟
                      </Button>
                    ))}
                  </div>
                </div>
                <Button className="w-full" onClick={saveNotifications} disabled={!overview || savingPush}>
                  <Save />{savingPush ? "保存中" : "保存推送配置"}
                </Button>
              </PopoverContent>
            </Popover>
          </div>
        </div>
      </header>

      {overview?.warnings.map((warning) => <div key={warning} className="mt-3 rounded-md border border-amber-700/50 bg-amber-950/30 px-3 py-2 text-sm text-amber-200">{warning}</div>)}
      <div className="mt-3">
        {loading && !overview ? <Skeleton className="h-[76px] w-full" /> : overview && <StatsGrid stats={overview.stats} />}
      </div>

      <main className="mt-3 grid items-start gap-3 lg:grid-cols-[340px_minmax(0,1fr)]">
        <Card className="gap-0 overflow-hidden py-0 lg:sticky lg:top-[72px]">
          <CardHeader className="flex-row items-baseline justify-between px-4 pb-2 pt-3.5">
            <CardTitle className="panel-title">Strategies</CardTitle>
            <span className="text-xs text-muted-foreground">{overview?.strategies.length ?? 0} 条</span>
          </CardHeader>
          <CardContent className="px-2 pb-2">
            <Table>
              <TableHeader><TableRow><TableHead>策略</TableHead><TableHead>状态</TableHead><TableHead className="text-right">净 PnL</TableHead></TableRow></TableHeader>
              <TableBody>
                {overview?.strategies.map((strategy) => {
                  const pnl = statsByName.get(strategy.name)?.pnl_usd ?? 0
                  return (
                    <TableRow key={strategy.name} data-state={selectedName === strategy.name ? "selected" : undefined}
                      data-clickable tabIndex={0} aria-label={`选择 ${strategy.name}`}
                      onClick={() => setSelectedName(strategy.name)}
                      onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); setSelectedName(strategy.name) } }}
                      className="cursor-pointer transition-colors hover:bg-accent/50 focus-visible:outline-primary data-[state=selected]:bg-accent data-[state=selected]:shadow-[inset_2px_0_0_var(--primary)]">
                      <TableCell className="max-w-[150px] truncate py-2 font-medium" title={strategy.name}>{strategy.name}</TableCell>
                      <TableCell className="whitespace-nowrap py-2 text-xs">{statusLabel(strategy)}</TableCell>
                      <TableCell className={`numeric py-2 text-right text-xs ${pnl >= 0 ? "text-primary" : "text-destructive"}`}>{money(pnl)}</TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </CardContent>
        </Card>

        <div className="grid min-w-0 content-start gap-3">
          <Card className="gap-0 py-0">
            <CardContent className="p-4">
              {draft ? <>
                <div className="flex flex-wrap items-center gap-2">
                  <h1 className="text-lg font-semibold">{draft.name}</h1>
                  <Badge variant="outline">{draft.symbol} {draft.horizon_min}m</Badge>
                  <Badge variant="secondary" className="ml-auto">{statusLabel(draft)}</Badge>
                </div>
                <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
                  <MiniStat label="区间净 PnL" value={money(selectedStats?.pnl_usd ?? 0)} tone={(selectedStats?.pnl_usd ?? 0) >= 0 ? "text-primary" : "text-destructive"} />
                  <MiniStat label="结算" value={String(selectedStats?.records ?? 0)} />
                  <MiniStat label="胜率" value={selectedStats?.records ? `${(selectedStats.win_rate * 100).toFixed(1)}%` : "—"} />
                  <MiniStat label="ROI" value={selectedStats?.spent_usd ? percent(selectedStats.roi) : "—"} tone={(selectedStats?.roi ?? 0) >= 0 ? "text-primary" : "text-destructive"} />
                </div>
                <div className="mt-3 grid gap-2 sm:grid-cols-2 xl:grid-cols-4">
                  <ToggleField id="strategy-enabled" label="启用策略" checked={draft.enabled} onChange={(enabled) => setDraft({ ...draft, enabled })} />
                  <ToggleField id="strategy-live" label="允许实盘" checked={draft.live} onChange={(live) => setDraft({ ...draft, live })} />
                  <ToggleField id="strategy-taker" label="Taker" checked={draft.taker} onChange={(taker) => setDraft({ ...draft, taker })} />
                  <ToggleField id="strategy-maker" label="Maker" checked={draft.maker} onChange={(maker) => setDraft({ ...draft, maker })} />
                </div>
                <div className="mt-3 grid items-end gap-3 sm:grid-cols-2 lg:grid-cols-[1fr_1fr_auto]">
                  <div><Label htmlFor="paper-stake">纸面额度 USDC</Label><Input id="paper-stake" className="numeric mt-1.5 text-base md:text-sm" type="number" min={1} max={100} step={1} value={draft.stake_usd} onChange={(event) => setDraft({ ...draft, stake_usd: Number(event.target.value) })} /></div>
                  {(draft.kind === "almach" || draft.live_clip_usd !== null) && <div><Label htmlFor="live-stake">实盘额度 USDC</Label><Input id="live-stake" className="numeric mt-1.5 text-base md:text-sm" type="number" min={1} max={100} step={1} value={draft.live_clip_usd ?? draft.stake_usd} onChange={(event) => setDraft({ ...draft, live_clip_usd: Number(event.target.value) })} /></div>}
                  <Button className="sm:col-span-2 lg:col-span-1" onClick={saveStrategy} disabled={saving}><Save />{saving ? "保存中" : "保存策略"}</Button>
                </div>
              </> : <Skeleton className="h-[220px]" />}
            </CardContent>
          </Card>

          <Card className="gap-0 overflow-hidden py-0">
            <CardHeader className="flex-row flex-wrap items-baseline justify-between gap-2 px-4 pb-2.5 pt-3.5">
              <CardTitle className="flex items-center gap-2 text-base"><ScrollText className="size-4 text-primary" />决策交易日志</CardTitle>
              <span className="text-xs text-muted-foreground">{draft?.name ?? ""} · 最近 {log.length} 条 · 点击行定位 K 线窗口</span>
            </CardHeader>
            <CardContent className="max-h-[420px] overflow-auto border-t px-0 pb-0">
              <Table className="[&_th]:sticky [&_th]:top-0 [&_th]:z-10 [&_th]:bg-card">
                <TableHeader><TableRow>
                  <TableHead className="pl-4">时间</TableHead>
                  <TableHead className="hidden sm:table-cell">窗口</TableHead>
                  <TableHead>事件</TableHead>
                  <TableHead className="hidden sm:table-cell">方向</TableHead>
                  <TableHead className="pr-4">详情</TableHead>
                </TableRow></TableHeader>
                <TableBody>
                  {log.length ? log.map((event, index) => {
                    const epoch = windowEpoch(event.slug)
                    return (
                      <TableRow key={`${event.ts}-${index}`} data-clickable tabIndex={0}
                        aria-label={`查看窗口 ${event.slug}`}
                        onClick={() => openWindow(event.slug)}
                        onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openWindow(event.slug) } }}
                        className="cursor-pointer transition-colors hover:bg-accent/50 focus-visible:outline-primary">
                        <TableCell className="numeric whitespace-nowrap py-2 pl-4 text-xs">{utcTime(event.ts, true)}</TableCell>
                        <TableCell className="hidden whitespace-nowrap py-2 text-xs text-muted-foreground sm:table-cell" title={event.slug}>{epoch ? utcTime(epoch, true) : event.slug}</TableCell>
                        <TableCell className="min-w-[96px] whitespace-normal py-2 text-xs">
                          <Badge variant="outline" className={`px-1.5 text-[11px] ${categoryTone[event.category] ?? categoryTone["其他"]}`}>{event.category}</Badge>
                          <span className="ml-1.5">{event.event}</span>
                        </TableCell>
                        <TableCell className="hidden py-2 text-xs sm:table-cell">{event.side || "—"}</TableCell>
                        <TableCell className="min-w-[120px] whitespace-normal py-2 pr-4 text-xs text-muted-foreground">{event.detail}</TableCell>
                      </TableRow>
                    )
                  }) : <TableRow><TableCell colSpan={5} className="h-24 text-center text-muted-foreground">{logLoading ? "日志加载中…" : "暂无决策记录"}</TableCell></TableRow>}
                </TableBody>
              </Table>
            </CardContent>
          </Card>

          <Card ref={marketRef} className="scroll-mt-[68px] gap-0 py-0">
            <CardHeader className="grid-cols-[minmax(0,1fr)] gap-2.5 px-4 pb-3 pt-3.5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div><CardTitle className="flex items-center gap-2 text-base"><Activity className="size-4 text-primary" />市场复盘</CardTitle><p className="mt-0.5 text-xs text-muted-foreground">UTC · 拖拽与滚轮缩放 · 图上标记为当前窗口决策</p></div>
                {market?.latest && <div className="numeric text-sm"><span className="text-muted-foreground">{selected?.symbol} 现货 </span><strong>{market.latest.spot_now.toLocaleString()}</strong>{market.latest.p_model !== null && <span className="ml-2 text-muted-foreground">模型 {(market.latest.p_model * 100).toFixed(1)}%</span>}</div>}
              </div>
              <div className="flex min-w-0 flex-wrap gap-2">
                <Select value={selectedSlug} onValueChange={setSelectedSlug} disabled={!market?.windows.length}>
                  <SelectTrigger className="w-0 min-w-0 max-w-[520px] flex-[1_0_100%] sm:w-full sm:flex-none" aria-label="市场窗口"><SelectValue className="min-w-0 truncate" placeholder="选择市场窗口" /></SelectTrigger>
                  <SelectContent>{market?.windows.map((window) => <SelectItem key={window.slug} value={window.slug}>{utcTime(window.start_ts, true)} · {window.slug}</SelectItem>)}</SelectContent>
                </Select>
                <Select value={interval} onValueChange={setIntervalValue}>
                  <SelectTrigger className="w-[100px]" aria-label="K 线周期"><SelectValue /></SelectTrigger>
                  <SelectContent>{["1s", "5s", "15s", "30s", "1min"].map((value) => <SelectItem key={value} value={value}>{value === "1min" ? "1 分钟" : value}</SelectItem>)}</SelectContent>
                </Select>
              </div>
            </CardHeader>
            <CardContent className="border-t px-3 pb-3 pt-3">
              <div className="mb-2 flex flex-wrap gap-4 text-xs text-muted-foreground"><span><i className="mr-1 inline-block size-2 bg-[#34d399]" />上涨</span><span><i className="mr-1 inline-block size-2 bg-[#f87171]" />下跌</span><span><i className="mr-1 inline-block size-2 rounded-full bg-[#60a5fa]" />Taker</span><span><i className="mr-1 inline-block size-2 rounded-full bg-[#34d399]" />Maker</span><span><i className="mr-1 inline-block size-2 rounded-full bg-[#f59e0b]" />跳过</span></div>
              {marketLoading && !market ? <Skeleton className="h-[360px]" /> : market?.candles.length ? <CandleChart candles={market.candles} decisions={market.decisions} /> : <div className="flex h-[360px] items-center justify-center rounded-md border border-dashed text-sm text-muted-foreground">当前市场没有可用行情</div>}
            </CardContent>
          </Card>
        </div>
      </main>
      <footer className="py-3 text-center text-xs text-muted-foreground">FastAPI · shadcn/ui · 静态本地渲染</footer>
    </div>
  )
}
