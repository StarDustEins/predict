import { useState, type FormEvent } from "react"
import { Eye, EyeOff, KeyRound, Server } from "lucide-react"
import { toast } from "sonner"
import { useApi } from "@/contexts/api-context"
import { Button } from "@/components/ui/button"
import {
  Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle,
} from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"

export function ConnectionDialog() {
  const { connectionOpen, setConnectionOpen } = useApi()
  return (
    <Dialog open={connectionOpen} onOpenChange={setConnectionOpen}>
      <DialogContent className="sm:max-w-lg">
        <ConnectionForm key={connectionOpen ? "open" : "closed"} />
      </DialogContent>
    </Dialog>
  )
}

function ConnectionForm() {
  const { settings, setConnectionOpen, updateConnection } = useApi()
  const [baseUrl, setBaseUrl] = useState(settings.baseUrl)
  const [token, setToken] = useState(settings.token)
  const [showToken, setShowToken] = useState(false)
  const [error, setError] = useState("")

  function submit(event: FormEvent) {
    event.preventDefault()
    const normalized = baseUrl.trim().replace(/\/$/, "")
    if (normalized) {
      try {
        const url = new URL(normalized)
        if (!["http:", "https:"].includes(url.protocol)) throw new Error()
        if (url.pathname !== "/" || url.search || url.hash) {
          setError("API 地址只能包含协议、主机和可选端口，不要填写接口路径。")
          return
        }
      } catch {
        setError("请输入完整地址，例如 http://127.0.0.1:8000；同源部署可留空。")
        return
      }
    }
    updateConnection({ baseUrl: normalized, token: token.trim() })
    toast.success("连接设置已更新", { description: "正在使用新配置重新请求 FastAPI。" })
  }

  return (
    <>
        <DialogHeader>
          <DialogTitle>FastAPI 连接</DialogTitle>
          <DialogDescription>
            同源部署无需填写地址。跨源服务需由服务端显式配置 CORS 允许来源。
          </DialogDescription>
        </DialogHeader>
        <form onSubmit={submit} className="space-y-5">
          <div className="space-y-2">
            <Label htmlFor="api-base-url" className="flex items-center gap-2">
              <Server className="size-4" /> API 地址
            </Label>
            <Input
              id="api-base-url"
              value={baseUrl}
              onChange={(event) => setBaseUrl(event.target.value)}
              placeholder="留空使用当前源，或 http://127.0.0.1:8000"
              autoComplete="url"
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="api-token" className="flex items-center gap-2">
              <KeyRound className="size-4" /> Bearer Token
            </Label>
            <div className="relative">
              <Input
                id="api-token"
                type={showToken ? "text" : "password"}
                value={token}
                onChange={(event) => setToken(event.target.value)}
                placeholder="未启用鉴权时可留空"
                autoComplete="current-password"
                className="pr-12"
              />
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="absolute right-0.5 top-0.5 size-9"
                onClick={() => setShowToken((visible) => !visible)}
                aria-label={showToken ? "隐藏 Token" : "显示 Token"}
              >
                {showToken ? <EyeOff /> : <Eye />}
              </Button>
            </div>
            <p className="text-xs leading-5 text-muted-foreground">
              Token 只保存在当前标签页的 sessionStorage，关闭标签页后清除，不进入 URL 或 localStorage。
            </p>
          </div>
          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => setConnectionOpen(false)}>取消</Button>
            <Button type="submit">保存并连接</Button>
          </DialogFooter>
        </form>
    </>
  )
}
