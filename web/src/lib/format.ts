export function safeNumber(value: unknown, fallback = 0): number {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return fallback;
}

export function formatUsd(
  value: unknown,
  opts?: { signed?: boolean; decimals?: number; compact?: boolean }
): string {
  const num = safeNumber(value, 0);
  const signed = opts?.signed ?? false;
  const decimals = opts?.decimals ?? 2;

  if (opts?.compact && Math.abs(num) >= 1000) {
    const abs = Math.abs(num);
    const formatted =
      abs >= 1_000_000
        ? `${(abs / 1_000_000).toFixed(2)}M`
        : `${(abs / 1_000).toFixed(2)}k`;
    const sign = num < 0 ? "-" : signed && num > 0 ? "+" : "";
    return `${sign}$${formatted}`;
  }

  const absFormatted = Math.abs(num).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });

  if (num < 0) return `-$${absFormatted}`;
  if (signed && num > 0) return `+$${absFormatted}`;
  return `$${absFormatted}`;
}

export function formatPct(
  value: unknown,
  opts?: { signed?: boolean; decimals?: number }
): string {
  const num = safeNumber(value, 0);
  const signed = opts?.signed ?? false;
  const decimals = opts?.decimals ?? 1;
  const sign = signed && num > 0 ? "+" : "";
  return `${sign}${num.toFixed(decimals)}%`;
}

export function formatShares(value: unknown, decimals = 1): string {
  const num = safeNumber(value, 0);
  return num.toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function formatInt(value: unknown): string {
  const num = Math.round(safeNumber(value, 0));
  return num.toLocaleString("en-US");
}

export function formatPrice(value: unknown): string {
  const num = safeNumber(value, 0);
  return `$${num.toFixed(3)}`;
}

export function formatLatencyMs(value: unknown): string {
  if (value === null || value === undefined) return "—";
  const num = safeNumber(value, NaN);
  if (!Number.isFinite(num)) return "—";
  return `${num.toFixed(1)} ms`;
}

export function formatBytes(bytes: unknown): string {
  const num = safeNumber(bytes, 0);
  if (num <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const idx = Math.min(
    Math.floor(Math.log(num) / Math.log(1024)),
    units.length - 1
  );
  const val = num / 1024 ** idx;
  return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function formatShortId(id: string | null | undefined, head = 6, tail = 4): string {
  if (!id) return "—";
  if (id.length <= head + tail + 3) return id;
  return `${id.slice(0, head)}…${id.slice(-tail)}`;
}

export function formatDurationSec(seconds: unknown): string {
  const num = safeNumber(seconds, 0);
  if (num < 1) return `${Math.round(num * 1000)}ms`;
  if (num < 60) return `${num.toFixed(1)}s`;
  const mins = Math.floor(num / 60);
  const rem = Math.round(num % 60);
  return `${mins}m ${rem}s`;
}

export function pnlColorClass(value: unknown): string {
  const num = safeNumber(value, 0);
  if (num > 0.0001) return "text-emerald-600 dark:text-emerald-400";
  if (num < -0.0001) return "text-rose-600 dark:text-rose-400";
  return "text-muted-foreground";
}
