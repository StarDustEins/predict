import type { MarketData, Mode, Notifications, Overview, Strategy, StrategyLog } from "./types"

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(body?.detail ?? `请求失败 (${response.status})`)
  }
  return response.json()
}

export const api = {
  overview: (mode: Mode, days: number) =>
    request<Overview>(`/api/overview?mode=${mode}&days=${days}`),
  market: (strategy: string, mode: Mode, interval: string, slug?: string) => {
    const params = new URLSearchParams({ strategy, mode, interval })
    if (slug) params.set("slug", slug)
    return request<MarketData>(`/api/market?${params}`)
  },
  strategyLog: (strategy: string, mode: Mode, limit = 100) => {
    const params = new URLSearchParams({ strategy, mode, limit: String(limit) })
    return request<StrategyLog>(`/api/strategy-log?${params}`)
  },
  saveStrategy: (fingerprint: string, strategy: Strategy) =>
    request<{ ok: boolean }>(`/api/strategies/${encodeURIComponent(strategy.name)}`, {
      method: "PUT",
      body: JSON.stringify({
        fingerprint,
        enabled: strategy.enabled,
        live: strategy.live,
        taker: strategy.taker,
        maker: strategy.maker,
        stake_usd: strategy.stake_usd,
        live_clip_usd: strategy.live_clip_usd,
      }),
    }),
  saveNotifications: (fingerprint: string, notifications: Notifications) =>
    request<{ ok: boolean }>("/api/notifications", {
      method: "PUT",
      body: JSON.stringify({ fingerprint, ...notifications }),
    }),
}
