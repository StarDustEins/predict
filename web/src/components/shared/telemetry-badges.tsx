import { Badge } from "@/components/ui/badge";
import type { DataSource, RiskTier, StrategySummary } from "@/lib/types";

export function ModeBadge({ mode }: { mode: string }) {
  const upper = (mode || "").toUpperCase();
  if (upper === "LIVE") {
    return (
      <Badge variant="emerald" className="font-mono text-[10px]">
        LIVE
      </Badge>
    );
  }
  return (
    <Badge variant="amber" className="font-mono text-[10px]">
      PAPER
    </Badge>
  );
}

export function FeedBadge({
  strategy,
}: {
  strategy: Pick<StrategySummary, "feed_type" | "uses_binance" | "strategy_class">;
}) {
  const isBinance =
    strategy.uses_binance !== undefined
      ? strategy.uses_binance
      : strategy.feed_type
        ? strategy.feed_type.toLowerCase().includes("binance") &&
          !strategy.feed_type.toLowerCase().includes("zero")
        : strategy.strategy_class !== "pure_poly";

  if (!isBinance) {
    return (
      <Badge variant="cyan" className="font-mono text-[10px]">
        Zero-Binance
      </Badge>
    );
  }
  return (
    <Badge variant="muted" className="font-mono text-[10px]">
      Binance BTC
    </Badge>
  );
}

export function RiskTierBadge({ tier }: { tier: RiskTier }) {
  const upper = (tier || "").toUpperCase();
  if (upper === "PROFIT") {
    return (
      <Badge variant="emerald" className="font-mono text-[10px]">
        PROFIT
      </Badge>
    );
  }
  if (upper === "WARMUP") {
    return (
      <Badge variant="cyan" className="font-mono text-[10px]">
        WARMUP
      </Badge>
    );
  }
  if (upper === "SMALL_LOSS") {
    return (
      <Badge variant="amber" className="font-mono text-[10px]">
        SMALL_LOSS
      </Badge>
    );
  }
  if (upper === "DEMOTED_PAPER") {
    return (
      <Badge variant="rose" className="font-mono text-[10px]">
        DEMOTED_PAPER
      </Badge>
    );
  }
  return (
    <Badge variant="muted" className="font-mono text-[10px]">
      {upper || "N/A"}
    </Badge>
  );
}

export function OutcomeBadge({ outcome }: { outcome: string | undefined }) {
  const upper = (outcome || "").toUpperCase();
  if (upper === "UP" || upper === "YES") {
    return (
      <Badge variant="emerald" className="font-mono text-[10px]">
        UP
      </Badge>
    );
  }
  if (upper === "DN" || upper === "DOWN" || upper === "NO") {
    return (
      <Badge variant="rose" className="font-mono text-[10px]">
        DN
      </Badge>
    );
  }
  return (
    <Badge variant="muted" className="font-mono text-[10px]">
      {upper || "—"}
    </Badge>
  );
}

export function LiquidityBadge({ liquidity }: { liquidity: string }) {
  const upper = (liquidity || "").toUpperCase();
  if (upper === "MAKER") {
    return (
      <Badge variant="cyan" className="font-mono text-[10px]">
        MAKER
      </Badge>
    );
  }
  return (
    <Badge variant="amber" className="font-mono text-[10px]">
      TAKER
    </Badge>
  );
}

export function DataSourcePill({ source }: { source: DataSource }) {
  if (source === "sqlite") {
    return (
      <div className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-mono font-medium text-emerald-700 dark:text-emerald-400">
        <span className="h-1.5 w-1.5 rounded-full bg-emerald-500 animate-telemetry-dot" />
        LIVE SQLITE
      </div>
    );
  }
  if (source === "demo") {
    return (
      <div className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-mono font-medium text-cyan-700 dark:text-cyan-300">
        <span className="h-1.5 w-1.5 rounded-full bg-cyan-500 animate-telemetry-dot" />
        DEMO LEDGER
      </div>
    );
  }
  return (
    <div className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-[11px] font-mono font-medium text-amber-700 dark:text-amber-400">
      <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
      OFFLINE PREVIEW
    </div>
  );
}
