import type {
  Health,
  ParamsResponse,
  ParamValue,
  ReportData,
  StatusSnapshot,
  Strategy,
  StrategyPatch,
} from "@/types/api"

const SESSION_KEY = "predict.console.connection.v1"

export interface ConnectionSettings {
  baseUrl: string
  token: string
}

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = "ApiError"
    this.status = status
  }
}

export function loadConnection(): ConnectionSettings {
  const fallback = { baseUrl: import.meta.env.VITE_API_BASE_URL ?? "", token: "" }
  try {
    const value = sessionStorage.getItem(SESSION_KEY)
    if (!value) return fallback
    const parsed = JSON.parse(value) as Partial<ConnectionSettings>
    return {
      baseUrl: typeof parsed.baseUrl === "string" ? parsed.baseUrl : fallback.baseUrl,
      token: typeof parsed.token === "string" ? parsed.token : "",
    }
  } catch {
    return fallback
  }
}

export function saveConnection(settings: ConnectionSettings) {
  try {
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(settings))
  } catch {
    // The client still works for this render when browser storage is unavailable.
  }
}

export class ApiClient {
  readonly baseUrl: string
  private readonly token: string

  constructor(settings: ConnectionSettings) {
    this.baseUrl = settings.baseUrl.trim().replace(/\/$/, "")
    this.token = settings.token.trim()
  }

  private async request<T>(path: string, init: RequestInit = {}, auth = true): Promise<T> {
    const headers = new Headers(init.headers)
    headers.set("Accept", "application/json")
    if (init.body) headers.set("Content-Type", "application/json")
    if (auth && this.token) headers.set("Authorization", `Bearer ${this.token}`)

    let response: Response
    try {
      response = await fetch(`${this.baseUrl}${path}`, {
        ...init,
        headers,
        cache: "no-store",
      })
    } catch (error) {
      throw new ApiError(error instanceof Error ? error.message : "网络请求失败", 0)
    }

    if (!response.ok) {
      let message = `请求失败 (${response.status})`
      try {
        const body = (await response.json()) as { detail?: unknown }
        if (typeof body.detail === "string") message = body.detail
        else if (Array.isArray(body.detail)) {
          message = body.detail
            .map((item: { msg?: string }) => item.msg)
            .filter(Boolean)
            .join("；")
        }
      } catch {
        // Keep the HTTP status message for non-JSON upstream errors.
      }
      throw new ApiError(message, response.status)
    }
    return (await response.json()) as T
  }

  health() {
    return this.request<Health>("/health", {}, false)
  }

  status() {
    return this.request<StatusSnapshot>("/status")
  }

  report(days: number) {
    return this.request<ReportData>(`/report/data?days=${days}`)
  }

  strategies() {
    return this.request<{ strategies: Strategy[] }>("/strategies")
  }

  patchStrategy(id: string, patch: StrategyPatch) {
    return this.request<Strategy>(`/strategies/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    })
  }

  clearStrategy(id: string, reason: string) {
    return this.request<Strategy>(
      `/strategies/${encodeURIComponent(id)}/overrides?reason=${encodeURIComponent(reason)}`,
      { method: "DELETE" },
    )
  }

  params() {
    return this.request<ParamsResponse>("/params")
  }

  patchParams(overrides: Record<string, ParamValue>, reason: string) {
    return this.request<{ ok: true; overrides: Record<string, ParamValue> }>("/params", {
      method: "PATCH",
      body: JSON.stringify({ overrides, reason }),
    })
  }

  deleteParam(name: string, reason: string) {
    return this.request<{ ok: true; overrides: Record<string, ParamValue> }>(
      `/params/${encodeURIComponent(name)}?reason=${encodeURIComponent(reason)}`,
      { method: "DELETE" },
    )
  }
}
