import { createContext, useContext, useMemo, useState, type ReactNode } from "react"
import { useQueryClient } from "@tanstack/react-query"
import { ApiClient, loadConnection, saveConnection, type ConnectionSettings } from "@/lib/api"

interface ApiContextValue {
  client: ApiClient
  settings: ConnectionSettings
  connectionOpen: boolean
  setConnectionOpen: (open: boolean) => void
  updateConnection: (settings: ConnectionSettings) => void
}

const ApiContext = createContext<ApiContextValue | null>(null)

export function ApiProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient()
  const [settings, setSettings] = useState<ConnectionSettings>(loadConnection)
  const [connectionOpen, setConnectionOpen] = useState(false)
  const client = useMemo(() => new ApiClient(settings), [settings])

  const value = useMemo<ApiContextValue>(() => ({
    client,
    settings,
    connectionOpen,
    setConnectionOpen,
    updateConnection: (next) => {
      saveConnection(next)
      setSettings(next)
      queryClient.clear()
      setConnectionOpen(false)
    },
  }), [client, settings, connectionOpen, queryClient])

  return <ApiContext.Provider value={value}>{children}</ApiContext.Provider>
}

export function useApi() {
  const context = useContext(ApiContext)
  if (!context) throw new Error("useApi must be used within ApiProvider")
  return context
}
