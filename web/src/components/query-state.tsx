import { AlertCircle, RefreshCw } from "lucide-react"
import { ApiError } from "@/lib/api"
import { useApi } from "@/contexts/api-context"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"

export function PageSkeleton() {
  return (
    <div className="space-y-5" aria-label="正在加载数据" aria-busy="true">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[0, 1, 2, 3].map((item) => <Skeleton key={item} className="h-36 rounded-xl" />)}
      </div>
      <Skeleton className="h-[380px] rounded-xl" />
    </div>
  )
}

export function QueryError({ error, retry }: { error: Error; retry: () => void }) {
  const { setConnectionOpen } = useApi()
  const unauthorized = error instanceof ApiError && error.status === 401
  return (
    <Alert variant="destructive" className="border-destructive/30 bg-card">
      <AlertCircle className="size-4" />
      <AlertTitle>{unauthorized ? "需要有效的 API Token" : "无法加载 FastAPI 数据"}</AlertTitle>
      <AlertDescription className="mt-2 space-y-4">
        <p>{error.message}</p>
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={retry}><RefreshCw />重试</Button>
          <Button variant="outline" size="sm" onClick={() => setConnectionOpen(true)}>连接设置</Button>
        </div>
      </AlertDescription>
    </Alert>
  )
}
