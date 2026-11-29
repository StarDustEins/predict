import { lazy, Suspense, type ReactNode } from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom"
import { ThemeProvider } from "next-themes"
import { TooltipProvider } from "@/components/ui/tooltip"
import { Toaster } from "@/components/ui/sonner"
import { ApiProvider } from "@/contexts/api-context"
import { AppShell } from "@/components/layout/app-shell"
import { PageSkeleton } from "@/components/query-state"

const DashboardPage = lazy(() => import("@/pages/dashboard-page").then((module) => ({ default: module.DashboardPage })))
const OrdersPage = lazy(() => import("@/pages/orders-page").then((module) => ({ default: module.OrdersPage })))
const StrategiesPage = lazy(() => import("@/pages/strategies-page").then((module) => ({ default: module.StrategiesPage })))
const ParamsPage = lazy(() => import("@/pages/params-page").then((module) => ({ default: module.ParamsPage })))

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: 1, refetchOnWindowFocus: false },
    mutations: { retry: 0 },
  },
})

function load(page: ReactNode) {
  return <Suspense fallback={<PageSkeleton />}>{page}</Suspense>
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <ApiProvider>
          <ThemeProvider attribute="class" defaultTheme="system" enableSystem storageKey="predict.console.theme" disableTransitionOnChange>
            <BrowserRouter basename="/console">
              <Routes>
                <Route element={<AppShell />}>
                  <Route index element={load(<DashboardPage />)} />
                  <Route path="orders" element={load(<OrdersPage />)} />
                  <Route path="strategies" element={load(<StrategiesPage />)} />
                  <Route path="params" element={load(<ParamsPage />)} />
                  <Route path="*" element={<Navigate to="/" replace />} />
                </Route>
              </Routes>
            </BrowserRouter>
            <Toaster position="bottom-right" closeButton richColors />
          </ThemeProvider>
        </ApiProvider>
      </TooltipProvider>
    </QueryClientProvider>
  )
}
