#!/usr/bin/env node
/**
 * Static export build for the poly-mm console.
 *
 *   pnpm build:static   ->   web/out/   (serve with FastAPI `--static-dir web/out`)
 *
 * `output: "export"` cannot include the dynamic `/api/[...path]` proxy route
 * handler, so this script temporarily moves `src/app/api` out of the app tree,
 * runs `NEXT_STATIC_EXPORT=1 next build`, and ALWAYS restores the route in a
 * `finally` block (also on SIGINT/SIGTERM). A stash left behind by a crashed
 * run is restored automatically on the next invocation.
 */
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, renameSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const webRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const apiDir = path.join(webRoot, "src", "app", "api");
const stashRoot = path.join(webRoot, ".static-export-stash");
const stashedApiDir = path.join(stashRoot, "api");
const outDir = path.join(webRoot, "out");
const distDir = path.join(webRoot, ".next");

const EXPECTED_PAGES = [
  "index.html",
  "strategies/index.html",
  "risk/index.html",
  "trades/index.html",
  "ops/index.html",
];

const rel = (p) => path.relative(webRoot, p) || ".";
const log = (msg) => console.log(`[build:static] ${msg}`);

function restoreApi() {
  if (!existsSync(stashedApiDir)) return;
  if (existsSync(apiDir)) {
    throw new Error(
      `Both ${rel(apiDir)} and ${rel(stashedApiDir)} exist; resolve manually before rebuilding.`
    );
  }
  renameSync(stashedApiDir, apiDir);
  rmSync(stashRoot, { recursive: true, force: true });
  log(`restored ${rel(apiDir)}`);
}

function stashApi() {
  if (!existsSync(apiDir)) {
    log(`no ${rel(apiDir)} directory found; nothing to move aside`);
    return false;
  }
  mkdirSync(stashRoot, { recursive: true });
  renameSync(apiDir, stashedApiDir);
  log(`moved ${rel(apiDir)} -> ${rel(stashedApiDir)} for the export build`);
  return true;
}

function resolveNextCommand() {
  // Prefer the package-manager shim (node_modules/.bin/next): pnpm's shim sets
  // NODE_PATH so `next build` can resolve eslint-config-next's plugins.
  const isWin = process.platform === "win32";
  const shim = path.join(webRoot, "node_modules", ".bin", isWin ? "next.cmd" : "next");
  if (existsSync(shim)) {
    return { command: shim, args: ["build"], shell: isWin };
  }
  const require = createRequire(import.meta.url);
  return {
    command: process.execPath,
    args: [require.resolve("next/dist/bin/next"), "build"],
    shell: false,
  };
}

function runNextBuild() {
  const { command, args, shell } = resolveNextCommand();
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      cwd: webRoot,
      stdio: "inherit",
      shell,
      env: { ...process.env, NEXT_STATIC_EXPORT: "1" },
    });
    child.on("error", reject);
    child.on("exit", (code, signal) => {
      if (code === 0) resolve();
      else reject(new Error(`next build failed (${signal ?? `exit ${code}`})`));
    });
  });
}

function verifyOutput() {
  const missing = EXPECTED_PAGES.filter((p) => !existsSync(path.join(outDir, p)));
  if (missing.length > 0) {
    throw new Error(`static export is missing: ${missing.map((p) => `out/${p}`).join(", ")}`);
  }
  log(`verified ${EXPECTED_PAGES.map((p) => `out/${p}`).join(", ")}`);
}

let restored = false;
function safeRestore() {
  if (restored) return;
  restored = true;
  restoreApi();
}

for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"]) {
  process.on(sig, () => {
    try {
      safeRestore();
    } finally {
      process.exit(130);
    }
  });
}

async function main() {
  // Recover from a previously interrupted run before touching anything.
  restoreApi();

  rmSync(outDir, { recursive: true, force: true });
  // Drop generated route types from a previous server build so the export
  // build does not type-check against the temporarily absent proxy route.
  rmSync(path.join(distDir, "types"), { recursive: true, force: true });

  stashApi();
  try {
    await runNextBuild();
  } finally {
    safeRestore();
    // The export build leaves `.next` in export mode; clear its generated route
    // types so `tsc --noEmit` / `next build` regenerate them for the server build.
    rmSync(path.join(distDir, "types"), { recursive: true, force: true });
  }

  if (!existsSync(path.join(apiDir, "[...path]", "route.ts"))) {
    throw new Error(`${rel(apiDir)}/[...path]/route.ts was not restored`);
  }
  verifyOutput();
  log(`done -> ${rel(outDir)}/ (serve with: poly-mm web --static-dir web/out)`);
}

main().catch((err) => {
  try {
    safeRestore();
  } catch (restoreErr) {
    console.error(`[build:static] restore failed: ${restoreErr.message}`);
  }
  console.error(`[build:static] ${err instanceof Error ? err.message : err}`);
  process.exit(1);
});
