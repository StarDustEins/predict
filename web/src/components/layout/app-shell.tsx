import { useEffect, useState, type ComponentType } from "react"
import { NavLink, Outlet, useLocation } from "react-router-dom"
import { useIsFetching, useQuery, useQueryClient } from "@tanstack/react-query"
import { useTheme } from "next-themes"
import {
  Activity, ExternalLink, LayoutDashboard, ListOrdered, Menu, Moon,
  RefreshCw, ServerCog, Settings2, SlidersHorizontal, Sun,
} from "lucide-react"
import { toast } from "sonner"
import { useApi } from "@/contexts/api-context"
import { cn } from "@/lib/utils"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import {
  Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle, SheetTrigger,
} from "@/components/ui/sheet"
import { ConnectionDialog } from "@/components/connection/connection-dialog"

const navigation: Array<{ to: string; label: string; icon: ComponentType<{ className?: string }> }> = [
  { to: "/", label: "交易总览", icon: LayoutDashboard },
  { to: "/orders", label: "订单明细", icon: ListOrdered },
  { to: "/strategies", label: "策略配置", icon: SlidersHorizontal },
  { to: "/params", label: "全局参数", icon: Settings2 },
]

const titles: Record<string, string> = {
  "/": "交易总览",
  "/orders": "订单明细",
  "/strategies": "策略配置",
  "/params": "全局参数",
}

function Navigation({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <nav aria-label="主导航" className="space-y-1">
      {navigation.map(({ to, label, icon: Icon }) => (
        <NavLink
          key={to}
          to={to}
          end={to === "/"}
          onClick={onNavigate}
          className={({ isActive }) => cn(
            "flex min-h-11 items-center gap-3 rounded-lg px-3 text-sm font-medium text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-sidebar-accent-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sidebar-ring",
            isActive && "bg-sidebar-accent text-sidebar-accent-foreground",
          )}
        >
          <Icon className="size-[18px] shrink-0" />
          {label}
        </NavLink>
      ))}
    </nav>
  )
}

function Brand() {
  return (
    <div className="flex h-16 items-center gap-3 px-3">
      <div className="flex size-9 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-sm">
        <Activity className="size-5" strokeWidth={2.2} />
      </div>
      <div>
        <div className="text-[15px] font-semibold tracking-tight">Predict Console</div>
        <div className="text-[11px] text-muted-foreground">交易策略控制面</div>
      </div>
    </div>
  )
}

export function AppShell() {
  const { client, settings, setConnectionOpen } = useApi()
  const queryClient = useQueryClient()
  const location = useLocation()
  const [mobileOpen, setMobileOpen] = useState(false)
  const { resolvedTheme, setTheme } = useTheme()
  const theme = resolvedTheme ?? "light"
  const fetching = useIsFetching()
  const health = useQuery({
    queryKey: ["health", client.baseUrl],
    queryFn: () => client.health(),
    retry: 1,
    refetchInterval: 30_000,
  })

  useEffect(() => {
    document.title = `${titles[location.pathname] ?? "控制台"} · Predict Console`
  }, [location.pathname])

  async function refresh() {
    await queryClient.invalidateQueries()
    toast.success("数据已刷新")
  }

  const mode = health.data?.mode
  const modeLabel = mode === "real_live" ? "实盘服务" : mode === "paper_readonly" ? "只读 / 模拟" : "连接中"

  return (
    <div className="min-h-screen">
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-60 border-r border-sidebar-border bg-sidebar lg:flex lg:flex-col">
        <Brand />
        <Separator className="bg-sidebar-border" />
        <div className="flex-1 px-3 py-5">
          <p className="mb-2 px-3 text-[11px] font-medium uppercase tracking-[0.16em] text-muted-foreground">工作区</p>
          <Navigation />
        </div>
        <div className="p-4">
          <div className="rounded-xl border bg-card p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium">服务状态</span>
              <span className={cn("size-2 rounded-full", health.data?.ok ? "bg-success" : "bg-muted-foreground")} aria-hidden="true" />
            </div>
            <p className="mt-2 text-xs leading-5 text-muted-foreground">
              {health.data ? `PID ${health.data.pid} · ${health.data.accepting_new ? "允许新开仓" : "暂停新开仓"}` : health.isError ? "健康检查失败" : "正在连接 FastAPI"}
            </p>
            <Button variant="outline" size="sm" className="mt-3 w-full" onClick={() => setConnectionOpen(true)}>连接设置</Button>
          </div>
          <a href="/report" target="_blank" rel="noreferrer" className="mt-3 flex min-h-11 items-center justify-center gap-2 rounded-lg text-xs text-muted-foreground transition-colors hover:text-foreground">
            旧版研究报告 <ExternalLink className="size-3.5" />
          </a>
        </div>
      </aside>

      <div className="lg:pl-60">
        <header className="sticky top-0 z-20 flex h-16 items-center gap-3 border-b bg-background/90 px-4 backdrop-blur-xl md:px-6">
          <Sheet open={mobileOpen} onOpenChange={setMobileOpen}>
            <SheetTrigger render={<Button variant="ghost" size="icon" className="size-11 lg:hidden" aria-label="打开导航" />}><Menu /></SheetTrigger>
            <SheetContent side="left" className="w-72 bg-sidebar p-0">
              <SheetHeader className="sr-only"><SheetTitle>主导航</SheetTitle><SheetDescription>切换控制台工作区</SheetDescription></SheetHeader>
              <Brand />
              <Separator />
              <div className="p-3"><Navigation onNavigate={() => setMobileOpen(false)} /></div>
            </SheetContent>
          </Sheet>
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2">
              <h1 className="truncate text-sm font-semibold md:text-base">{titles[location.pathname] ?? "控制台"}</h1>
              <Badge variant={mode === "real_live" ? "destructive" : "secondary"} className="hidden sm:inline-flex">{modeLabel}</Badge>
              {health.data && !health.data.accepting_new && <Badge variant="outline" className="hidden md:inline-flex">已暂停新开仓</Badge>}
            </div>
            <p className="hidden text-xs text-muted-foreground md:block">FastAPI 实时控制与脱敏账本分析</p>
          </div>
          <Button variant="ghost" size="sm" className="hidden md:inline-flex" onClick={() => setConnectionOpen(true)}>
            <ServerCog />{settings.baseUrl ? "远程 API" : "同源 API"}
          </Button>
          <Button variant="ghost" size="icon" className="size-11" onClick={refresh} aria-label="刷新全部数据" disabled={fetching > 0}>
            <RefreshCw className={cn(fetching > 0 && "animate-spin")} />
          </Button>
          <Button variant="ghost" size="icon" className="size-11" onClick={() => setTheme(theme === "dark" ? "light" : "dark")} aria-label={theme === "dark" ? "切换浅色模式" : "切换深色模式"}>
            {theme === "dark" ? <Sun /> : <Moon />}
          </Button>
        </header>
        <main className="mx-auto w-full max-w-[1680px] p-4 md:p-6 xl:p-8">
          <Outlet />
        </main>
      </div>
      <ConnectionDialog />
    </div>
  )
}
