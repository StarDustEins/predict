import path from "node:path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vite"

const apiTarget = process.env.PREDICT_API_PROXY ?? "http://127.0.0.1:8000"
const proxiedPaths = ["/health", "/status", "/params", "/strategies", "/orders", "/report"]

export default defineConfig({
  base: "/console/",
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "./src") } },
  server: {
    port: 5173,
    proxy: Object.fromEntries(
      proxiedPaths.map((route) => [route, { target: apiTarget, changeOrigin: true }]),
    ),
  },
})
