import {
  applyFallbackRiskAction,
  getFallbackCheckpoints,
  getFallbackHealth,
  getFallbackLatency,
  getFallbackOps,
  getFallbackOverview,
  getFallbackRisk,
  getFallbackStrategies,
  getFallbackStrategyDetail,
  getFallbackTrades,
} from "./fallback-data";
import type {
  CheckpointsResponse,
  HealthResponse,
  LatencyResponse,
  ModeFilter,
  OpsResponse,
  OverviewResponse,
  RiskActionResponse,
  RiskResponse,
  StrategiesResponse,
  StrategyDetailResponse,
  TradesResponse,
} from "./types";

async function fetchJson<T>(
  url: string,
  init?: RequestInit
): Promise<T> {
  const res = await fetch(url, {
    ...init,
    cache: "no-store",
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
  }

  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  try {
    return await fetchJson<HealthResponse>("/api/health");
  } catch {
    return getFallbackHealth();
  }
}

export async function fetchOverview(
  mode: ModeFilter = "ALL"
): Promise<OverviewResponse> {
  try {
    const qs = new URLSearchParams({ mode });
    return await fetchJson<OverviewResponse>(`/api/overview?${qs.toString()}`);
  } catch {
    return getFallbackOverview(mode);
  }
}

export async function fetchStrategies(): Promise<StrategiesResponse> {
  try {
    return await fetchJson<StrategiesResponse>("/api/strategies");
  } catch {
    return getFallbackStrategies();
  }
}

export async function fetchStrategyDetail(
  strategyId: string
): Promise<StrategyDetailResponse> {
  try {
    return await fetchJson<StrategyDetailResponse>(
      `/api/strategies/${encodeURIComponent(strategyId)}`
    );
  } catch {
    return getFallbackStrategyDetail(strategyId);
  }
}

export async function fetchTrades(params: {
  tab: "windows" | "fills";
  mode?: ModeFilter;
  strategy_id?: string;
  symbol?: string;
  q?: string;
  limit?: number;
  offset?: number;
}): Promise<TradesResponse> {
  try {
    const qs = new URLSearchParams();
    qs.set("tab", params.tab);
    if (params.mode) qs.set("mode", params.mode);
    if (params.strategy_id && params.strategy_id !== "ALL") {
      qs.set("strategy_id", params.strategy_id);
    }
    if (params.symbol && params.symbol !== "ALL") {
      qs.set("symbol", params.symbol);
    }
    if (params.q && params.q.trim() !== "") {
      qs.set("q", params.q.trim());
    }
    qs.set("limit", String(params.limit ?? 50));
    qs.set("offset", String(params.offset ?? 0));
    return await fetchJson<TradesResponse>(`/api/trades?${qs.toString()}`);
  } catch {
    return getFallbackTrades(params);
  }
}

export async function fetchCheckpoints(): Promise<CheckpointsResponse> {
  try {
    return await fetchJson<CheckpointsResponse>("/api/checkpoints");
  } catch {
    return getFallbackCheckpoints();
  }
}

export async function fetchRisk(): Promise<RiskResponse> {
  try {
    return await fetchJson<RiskResponse>("/api/risk");
  } catch {
    return getFallbackRisk();
  }
}

export async function demoteStrategy(
  strategyId: string,
  reason?: string
): Promise<RiskActionResponse> {
  try {
    return await fetchJson<RiskActionResponse>(
      `/api/risk/${encodeURIComponent(strategyId)}/demote`,
      {
        method: "POST",
        body: JSON.stringify(reason ? { reason } : {}),
      }
    );
  } catch {
    return applyFallbackRiskAction(strategyId, "demote", reason);
  }
}

export async function promoteStrategy(
  strategyId: string,
  reason?: string
): Promise<RiskActionResponse> {
  try {
    return await fetchJson<RiskActionResponse>(
      `/api/risk/${encodeURIComponent(strategyId)}/promote`,
      {
        method: "POST",
        body: JSON.stringify(reason ? { reason } : {}),
      }
    );
  } catch {
    return applyFallbackRiskAction(strategyId, "promote", reason);
  }
}

export async function fetchOps(): Promise<OpsResponse> {
  try {
    return await fetchJson<OpsResponse>("/api/ops");
  } catch {
    return getFallbackOps();
  }
}

export async function runLatencyProbe(): Promise<{
  data: LatencyResponse;
  offline: boolean;
}> {
  try {
    const data = await fetchJson<LatencyResponse>("/api/ops/latency", {
      method: "POST",
    });
    return { data, offline: false };
  } catch {
    // Slight deterministic jitter for offline preview feedback
    const base = getFallbackLatency();
    return {
      offline: true,
      data: {
        ...base,
        timestamp_utc: new Date().toISOString(),
        endpoints: base.endpoints.map((ep, idx) => ({
          ...ep,
          p50_ms:
            ep.p50_ms !== null
              ? Number((ep.p50_ms + ((idx % 2 === 0 ? 1 : -1) * 0.6)).toFixed(1))
              : null,
          p95_ms:
            ep.p95_ms !== null
              ? Number((ep.p95_ms + ((idx % 2 === 0 ? 1 : -1) * 1.1)).toFixed(1))
              : null,
        })),
      },
    };
  }
}
