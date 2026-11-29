import { useMemo } from "react"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { useApi } from "@/contexts/api-context"
import { normalizeReport } from "@/lib/metrics"

export function useReport(days: number) {
  const { client } = useApi()
  const query = useQuery({
    queryKey: ["report", client.baseUrl, days],
    queryFn: () => client.report(days),
    placeholderData: keepPreviousData,
    staleTime: 15_000,
  })
  const records = useMemo(
    () => (query.data ? normalizeReport(query.data) : []),
    [query.data],
  )
  return { ...query, records }
}

export function useStrategies() {
  const { client } = useApi()
  return useQuery({
    queryKey: ["strategies", client.baseUrl],
    queryFn: () => client.strategies(),
    refetchInterval: 30_000,
    placeholderData: keepPreviousData,
  })
}

export function useParams() {
  const { client } = useApi()
  return useQuery({
    queryKey: ["params", client.baseUrl],
    queryFn: () => client.params(),
    placeholderData: keepPreviousData,
  })
}

export function useStatus() {
  const { client } = useApi()
  return useQuery({
    queryKey: ["status", client.baseUrl],
    queryFn: () => client.status(),
    refetchInterval: 30_000,
    placeholderData: keepPreviousData,
  })
}
