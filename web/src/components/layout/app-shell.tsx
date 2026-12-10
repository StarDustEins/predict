"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTheme } from "next-themes";
import {
  Activity,
  ArrowLeftRight,
  Layers,
  LayoutDashboard,
  Lock,
  Menu,
  Moon,
  RefreshCw,
  ShieldCheck,
  Sun,
  TriangleAlert,
  WifiOff,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { useTerminal, type RefreshInterval } from "@/components/providers";
import { DataSourcePill } from "@/components/shared/telemetry-badges";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";

interface NavItem {
  href: string;
  label: string;
  title: string;
  subtitle: string;
  icon: React.ComponentType<{ className?: string; strokeWidth?: number }>;
}

const NAV_ITEMS: NavItem[] = [
  {
    href: "/",
    label: "总览",
    title: "量化舰队总览",
    subtitle: "累计盈亏、资金循环与多策略实时遥测",
    icon: LayoutDashboard,
  },
  {
    href: "/strategies",
    label: "策略",
    title: "策略舰队检视器",
    subtitle: "单策略绩效、动态预算、成交明细与参数清单",
    icon: Layers,
  },
  {
    href: "/risk",
    label: "风险引擎",
    title: "动态组合风险引擎",
    subtitle: "自适应权重再平衡、等级迁移与操作员控制",
    icon: ShieldCheck,
  },
  {
    href: "/trades",
    label: "台账",
    title: "执行台账与检查点",
    subtitle: "已结算窗口、Maker/Taker 成交与在途库存仓位",
    icon: ArrowLeftRight,
  },
  {
    href: "/ops",
    label: "运维",
    title: "基础设施与遥测",
    subtitle: "主机健康、SQLite WAL 完整性、端点延迟与每日维护",
    icon: Activity,
  },
];

function BrandMark() {
  return (
    <svg
      width="26"
      height="26"
      viewBox="0 0 28 28"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className="shrink-0"
    >
      <rect
        x="1"
        y="1"
        width="26"
        height="26"
        rx="7"
        className="fill-cyan-500/10 stroke-cyan-500/40"
        strokeWidth="1.25"
      />
      <path
        d="M14 5.5L21.5 14L14 22.5L6.5 14L14 5.5Z"
        className="stroke-cyan-500 dark:stroke-cyan-400"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M14 10L17.5 14L14 18L10.5 14L14 10Z"
        className="fill-cyan-500/25 stroke-emerald-500 dark:stroke-emerald-400"
        strokeWidth="1.25"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function SidebarContent({
  pathname,
  serviceName,
  onNavigate,
}: {
  pathname: string;
  serviceName: string;
  onNavigate?: () => void;
}) {
  return (
    <div className="flex h-full flex-col justify-between bg-card/95 backdrop-blur-md">
      <div>
        {/* Brand Header */}
        <div className="flex items-center gap-2.5 border-b border-border px-4 py-4">
          <BrandMark />
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span className="text-sm font-semibold tracking-tight text-foreground">
                poly-mm
              </span>
              <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-cyan-700 dark:text-cyan-300">
                v1.0
              </span>
            </div>
            <p className="truncate font-mono text-[10px] text-muted-foreground">
              NautilusTrader 2.0
            </p>
          </div>
        </div>

        {/* Navigation Links */}
        <nav className="space-y-0.5 px-2.5 py-3" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active =
              item.href === "/"
                ? pathname === "/"
                : pathname.startsWith(item.href);

            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={onNavigate}
                className={cn(
                  "group relative flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition-colors duration-150 cursor-pointer",
                  active
                    ? "bg-accent/80 text-foreground"
                    : "text-muted-foreground hover:bg-accent/45 hover:text-foreground"
                )}
              >
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute left-0 top-1.5 bottom-1.5 w-[2.5px] rounded-r-full bg-primary"
                  />
                )}
                <Icon
                  className={cn(
                    "h-4 w-4 shrink-0 transition-colors",
                    active
                      ? "text-primary"
                      : "text-muted-foreground group-hover:text-foreground"
                  )}
                  strokeWidth={1.75}
                />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>
      </div>

      {/* Execution Invariant Footer */}
      <div className="p-3">
        <div className="rounded-xl border border-border/80 bg-secondary/50 p-3">
          <div className="flex items-center gap-1.5 text-[11px] font-mono font-medium text-emerald-700 dark:text-emerald-400">
            <Lock className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
            <span>100% 只买不卖 · 0 卖出</span>
          </div>
          <p className="mt-1.5 truncate font-mono text-[10px] text-muted-foreground">
            服务：{serviceName}
          </p>
        </div>
      </div>
    </div>
  );
}

function ApiStatusBanner({
  offline,
  apiError,
  isRefreshing,
  onRetry,
}: {
  offline: boolean;
  apiError: string | null;
  isRefreshing: boolean;
  onRetry: () => void;
}) {
  const Icon = offline ? WifiOff : TriangleAlert;
  const title = offline
    ? "FastAPI 后端不可达 · 正在展示离线预览数据"
    : "API 请求失败";
  const detail = offline
    ? `以下数据不是实时的，API 恢复连接前风险操作已禁用。${
        apiError ? ` 最近错误：${apiError}` : ""
      }`
    : apiError ?? "";

  return (
    <div
      role="status"
      aria-live="polite"
      className="mb-4 flex flex-col gap-2.5 rounded-lg border border-amber-500/30 bg-amber-500/[0.07] px-3.5 py-2.5 sm:flex-row sm:items-center sm:justify-between"
    >
      <div className="flex min-w-0 items-start gap-2.5">
        <Icon
          className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400"
          strokeWidth={1.75}
        />
        <div className="min-w-0">
          <p className="text-xs font-medium text-amber-800 dark:text-amber-200">
            {title}
          </p>
          {detail && (
            <p
              className="mt-0.5 line-clamp-2 break-words font-mono text-[11px] text-amber-700/90 dark:text-amber-300/75"
              title={apiError ?? undefined}
            >
              {detail}
            </p>
          )}
        </div>
      </div>
      <Button
        variant="outline"
        size="sm"
        onClick={onRetry}
        disabled={isRefreshing}
        className="h-7 shrink-0 self-start border-amber-500/40 text-amber-800 hover:bg-amber-500/10 dark:text-amber-200 sm:self-center"
      >
        <RefreshCw
          className={cn("h-3.5 w-3.5", isRefreshing && "animate-spin")}
          strokeWidth={1.75}
        />
        {isRefreshing ? "重试中…" : "重试"}
      </Button>
    </div>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const { resolvedTheme, setTheme } = useTheme();
  const {
    dataSource,
    serviceName,
    refreshInterval,
    setRefreshInterval,
    isRefreshing,
    triggerRefresh,
    lastUpdatedAt,
    apiError,
  } = useTerminal();

  const [mobileOpen, setMobileOpen] = React.useState(false);
  const [mounted, setMounted] = React.useState(false);

  React.useEffect(() => {
    setMounted(true);
  }, []);

  const currentNav =
    NAV_ITEMS.find((item) =>
      item.href === "/" ? pathname === "/" : pathname.startsWith(item.href)
    ) ?? NAV_ITEMS[0];

  return (
    <div className="min-h-screen bg-background text-foreground terminal-grid-bg">
      {/* Desktop Left Navigation Rail (224px) */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-[224px] border-r border-border lg:block">
        <SidebarContent pathname={pathname} serviceName={serviceName} />
      </aside>

      {/* Mobile Navigation Sheet */}
      <Sheet open={mobileOpen} onOpenChange={setMobileOpen}>
        <SheetContent side="left" className="p-0 w-64">
          <SheetHeader className="sr-only">
            <SheetTitle>导航</SheetTitle>
          </SheetHeader>
          <SidebarContent
            pathname={pathname}
            serviceName={serviceName}
            onNavigate={() => setMobileOpen(false)}
          />
        </SheetContent>
      </Sheet>

      {/* Main Content Area */}
      <div className="lg:pl-[224px] flex min-h-screen flex-col">
        {/* Sticky Minimalist Top Bar */}
        <header className="sticky top-0 z-20 border-b border-border bg-background/85 backdrop-blur-md">
          <div className="flex h-14 items-center justify-between gap-3 px-4 sm:px-6">
            <div className="flex min-w-0 items-center gap-3">
              <Button
                variant="ghost"
                size="icon"
                className="lg:hidden"
                aria-label="打开导航菜单"
                onClick={() => setMobileOpen(true)}
              >
                <Menu className="h-4 w-4" strokeWidth={1.75} />
              </Button>

              <div className="min-w-0">
                <h1 className="truncate text-sm font-semibold tracking-tight text-foreground">
                  {currentNav.title}
                </h1>
                <p className="hidden truncate text-[11px] text-muted-foreground sm:block">
                  {currentNav.subtitle}
                </p>
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-2">
              <DataSourcePill source={dataSource} />

              <div className="hidden sm:flex items-center">
                <Select
                  value={refreshInterval}
                  onValueChange={(val) =>
                    setRefreshInterval(val as RefreshInterval)
                  }
                >
                  <SelectTrigger
                    aria-label="自动刷新间隔"
                    className="h-8 w-[84px] font-mono text-[11px]"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="off">关闭</SelectItem>
                    <SelectItem value="5">5秒</SelectItem>
                    <SelectItem value="15">15秒</SelectItem>
                    <SelectItem value="30">30秒</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="outline"
                    size="icon"
                    aria-label="刷新遥测数据"
                    onClick={triggerRefresh}
                    disabled={isRefreshing}
                  >
                    <RefreshCw
                      className={cn(
                        "h-3.5 w-3.5",
                        isRefreshing && "animate-spin"
                      )}
                      strokeWidth={1.75}
                    />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  {lastUpdatedAt
                    ? `立即刷新 · 上次同步 ${lastUpdatedAt}`
                    : "立即刷新"}
                </TooltipContent>
              </Tooltip>

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="outline"
                    size="icon"
                    aria-label="切换明暗主题"
                    onClick={() =>
                      setTheme(resolvedTheme === "light" ? "dark" : "light")
                    }
                  >
                    {mounted && resolvedTheme === "light" ? (
                      <Moon className="h-3.5 w-3.5" strokeWidth={1.75} />
                    ) : (
                      <Sun className="h-3.5 w-3.5" strokeWidth={1.75} />
                    )}
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  切换到{mounted && resolvedTheme === "light" ? "深色" : "浅色"}模式
                </TooltipContent>
              </Tooltip>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-5 sm:px-6 sm:py-6">
          {(dataSource === "offline" || apiError) && (
            <ApiStatusBanner
              offline={dataSource === "offline"}
              apiError={apiError}
              isRefreshing={isRefreshing}
              onRetry={triggerRefresh}
            />
          )}
          {children}
        </main>
      </div>
    </div>
  );
}
