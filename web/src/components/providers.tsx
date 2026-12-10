"use client";

import * as React from "react";
import { ThemeProvider } from "next-themes";
import { TooltipProvider } from "@/components/ui/tooltip";
import { Toaster } from "@/components/ui/sonner";
import { subscribeApiStatus } from "@/lib/api";
import type { DataSource } from "@/lib/types";

export type RefreshInterval = "off" | "5" | "15" | "30";

interface TerminalContextValue {
  dataSource: DataSource;
  setDataSource: (source: DataSource) => void;
  serviceName: string;
  setServiceName: (name: string) => void;
  refreshInterval: RefreshInterval;
  setRefreshInterval: (interval: RefreshInterval) => void;
  refreshTick: number;
  isRefreshing: boolean;
  setIsRefreshing: (v: boolean) => void;
  triggerRefresh: () => void;
  lastUpdatedAt: string | null;
  markUpdated: () => void;
  /** Last API/network error surfaced to the operator (null when healthy). */
  apiError: string | null;
  setApiError: (error: string | null) => void;
}

const TerminalContext = React.createContext<TerminalContextValue | null>(null);

export function useTerminal() {
  const ctx = React.useContext(TerminalContext);
  if (!ctx) {
    throw new Error("useTerminal must be used inside Providers");
  }
  return ctx;
}

export function Providers({ children }: { children: React.ReactNode }) {
  const [dataSource, setDataSource] = React.useState<DataSource>("sqlite");
  const [serviceName, setServiceName] = React.useState<string>("poly-mm-nautilus");
  const [refreshInterval, setRefreshInterval] =
    React.useState<RefreshInterval>("15");
  const [refreshTick, setRefreshTick] = React.useState<number>(0);
  const [isRefreshing, setIsRefreshing] = React.useState<boolean>(false);
  const [lastUpdatedAt, setLastUpdatedAt] = React.useState<string | null>(null);
  const [apiError, setApiError] = React.useState<string | null>(null);

  // Every read in lib/api reports connectivity: a fallback to offline preview
  // data raises the shell warning banner, the next successful read clears it.
  React.useEffect(() => {
    return subscribeApiStatus((event) => {
      if (event.kind === "online") {
        setApiError(null);
        setDataSource(event.dataSource);
      } else {
        setApiError(event.error);
        setDataSource("offline");
      }
    });
  }, []);

  const triggerRefresh = React.useCallback(() => {
    setRefreshTick((t) => t + 1);
  }, []);

  const markUpdated = React.useCallback(() => {
    const now = new Date();
    setLastUpdatedAt(
      now.toLocaleTimeString("en-GB", {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false,
      })
    );
  }, []);

  React.useEffect(() => {
    if (refreshInterval === "off") return;
    const ms = Number(refreshInterval) * 1000;
    if (!Number.isFinite(ms) || ms <= 0) return;
    const id = window.setInterval(() => {
      setRefreshTick((t) => t + 1);
    }, ms);
    return () => window.clearInterval(id);
  }, [refreshInterval]);

  const value = React.useMemo<TerminalContextValue>(
    () => ({
      dataSource,
      setDataSource,
      serviceName,
      setServiceName,
      refreshInterval,
      setRefreshInterval,
      refreshTick,
      isRefreshing,
      setIsRefreshing,
      triggerRefresh,
      lastUpdatedAt,
      markUpdated,
      apiError,
      setApiError,
    }),
    [
      dataSource,
      serviceName,
      refreshInterval,
      refreshTick,
      isRefreshing,
      triggerRefresh,
      lastUpdatedAt,
      markUpdated,
      apiError,
    ]
  );

  return (
    <ThemeProvider
      attribute="class"
      defaultTheme="dark"
      enableSystem={false}
      disableTransitionOnChange
    >
      <TooltipProvider delayDuration={200}>
        <TerminalContext.Provider value={value}>
          {children}
          <Toaster />
        </TerminalContext.Provider>
      </TooltipProvider>
    </ThemeProvider>
  );
}
