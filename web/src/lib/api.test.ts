import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ApiClient, loadConnection, saveConnection } from "./api"

describe("ApiClient", () => {
  beforeEach(() => { sessionStorage.clear(); localStorage.clear() })
  afterEach(() => { vi.unstubAllGlobals() })

  it("sends Bearer auth without putting the token in the URL", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ orders: [] }), { status: 200 }))
    vi.stubGlobal("fetch", fetchMock)
    const client = new ApiClient({ baseUrl: "http://localhost:8000/", token: " secret " })
    await client.report(30)
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe("http://localhost:8000/report/data?days=30")
    expect(url).not.toContain("secret")
    expect(new Headers(init.headers).get("Authorization")).toBe("Bearer secret")
    expect(init.cache).toBe("no-store")
  })

  it("keeps the health probe unauthenticated", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ ok: true }), { status: 200 }))
    vi.stubGlobal("fetch", fetchMock)
    await new ApiClient({ baseUrl: "", token: "secret" }).health()
    expect(new Headers(fetchMock.mock.calls[0][1].headers).has("Authorization")).toBe(false)
  })

  it("surfaces FastAPI validation detail and status", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "min_ask 必须小于 max_ask" }), { status: 422 })))
    const request = new ApiClient({ baseUrl: "", token: "" }).params()
    await expect(request).rejects.toMatchObject({ status: 422, message: "min_ask 必须小于 max_ask" })
  })

  it("persists credentials only in tab-scoped session storage", () => {
    saveConnection({ baseUrl: "http://localhost:8000", token: "tab-token" })
    expect(loadConnection().token).toBe("tab-token")
    expect(localStorage.length).toBe(0)
  })
})
