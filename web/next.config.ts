import path from "path";
import type { NextConfig } from "next";

/**
 * `NEXT_STATIC_EXPORT=1` (set by `pnpm build:static`) produces a fully static
 * `out/` bundle that FastAPI can serve via `--static-dir web/out`. In that mode
 * the `/api/[...path]` proxy route is moved aside by `scripts/build-static.mjs`
 * because the console and FastAPI share the same origin.
 *
 * Without the flag, `pnpm dev` / `pnpm build` / `pnpm start` run a normal
 * Next.js server whose `/api/*` route handler proxies to `POLY_MM_API_URL`.
 */
const isStaticExport = process.env.NEXT_STATIC_EXPORT === "1";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  outputFileTracingRoot: path.join(__dirname),
  ...(isStaticExport
    ? {
        output: "export" as const,
        trailingSlash: true,
        images: { unoptimized: true },
      }
    : {}),
};

export default nextConfig;
