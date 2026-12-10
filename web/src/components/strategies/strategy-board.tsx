"use client";

import { formatInt, formatPct, formatUsd, pnlColorClass } from "@/lib/format";
import type { StrategySummary } from "@/lib/types";
import { cn } from "@/lib/utils";
import { ModeBadge } from "@/components/shared/telemetry-badges";
import { Progress } from "@/components/ui/progress";

export function readParticipation(strategy: StrategySummary): {
  pct: number | null;
  traded: number;
  settled: number;
} {
  const settled = strategy.settled_windows ?? strategy.total_windows ?? 0;
  if (strategy.participation_pct !== undefined) {
    return {
      pct: strategy.participation_pct,
      traded: strategy.participation_trades ?? 0,
      settled,
    };
  }
  if (settled > 0) {
    return {
      pct: (strategy.traded_windows / settled) * 100,
      traded: strategy.traded_windows,
      settled,
    };
  }
  return { pct: null, traded: 0, settled: 0 };
}

function runStatus(strategy: StrategySummary): { label: string; dot: string } {
  if (strategy.enabled === false || strategy.status === "DISABLED") {
    return { label: "已停", dot: "bg-muted-foreground" };
  }
  if (strategy.paused) {
    return { label: "已暂停", dot: "bg-amber-500" };
  }
  if (strategy.in_position) {
    return { label: "持仓中", dot: "bg-cyan-500 animate-pulse" };
  }
  return { label: "运行中", dot: "bg-emerald-500" };
}

function shortBj(value: string | undefined): string {
  if (!value) return "—";
  const match = value.match(/\d{4}-(\d{2}-\d{2})[ T](\d{2}:\d{2})/);
  if (match) return `${match[1]} ${match[2]}`;
  return value;
}

export function ParticipationText({
  strategy,
  className,
}: {
  strategy: StrategySummary;
  className?: string;
}) {
  const participation = readParticipation(strategy);
  if (participation.pct == null || participation.settled <= 0) {
    return <span className={cn("text-muted-foreground", className)}>—</span>;
  }
  return (
    <span className={cn("tabular-nums", className)}>
      {formatPct(participation.pct, { decimals: 1 })}
      <span className="mt-0.5 block text-[10px] font-normal text-muted-foreground">
        {formatInt(participation.traded)}/{formatInt(participation.settled)}
      </span>
    </span>
  );
}

function StrategyCard({
  strategy,
  selected,
  onSelect,
}: {
  strategy: StrategySummary;
  selected: boolean;
  onSelect: (id: string) => void;
}) {
  const participation = readParticipation(strategy);
  const status = runStatus(strategy);
  const market = strategy.market || `${strategy.symbol} ${strategy.timeframe}`;
  const bar =
    participation.pct == null ? 0 : Math.max(0, Math.min(100, participation.pct));

  return (
    <button
      type="button"
      onClick={() => onSelect(strategy.strategy_id)}
      className={cn(
        "flex w-full flex-col gap-3 rounded-xl border bg-card p-3.5 text-left transition-colors hover:bg-accent/40",
        selected ? "border-primary ring-1 ring-primary/40" : "border-border"
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="truncate text-sm font-medium text-foreground">
              {strategy.label}
            </span>
            <ModeBadge mode={strategy.mode} />
          </div>
          <div className="mt-1 font-mono text-[10px] text-muted-foreground">
            {market} · {strategy.strategy_class}
          </div>
        </div>
        <span className="inline-flex shrink-0 items-center gap-1.5 font-mono text-[10px] text-muted-foreground">
          <span className={cn("h-1.5 w-1.5 rounded-full", status.dot)} />
          {status.label}
        </span>
      </div>

      <div className="grid grid-cols-3 gap-2">
        <div>
          <div className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
            出手率
          </div>
          <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-foreground">
            {participation.pct == null ? "—" : formatPct(participation.pct, { decimals: 1 })}
          </div>
          <div className="font-mono text-[10px] text-muted-foreground">
            {participation.settled > 0
              ? `${formatInt(participation.traded)} / ${formatInt(participation.settled)} 窗`
              : "尚无结算"}
          </div>
        </div>
        <div>
          <div className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
            胜率
          </div>
          <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-foreground">
            {formatPct(strategy.win_rate_pct, { decimals: 1 })}
          </div>
          <div className="font-mono text-[10px] text-muted-foreground">
            {formatInt(strategy.wins)}W / {formatInt(strategy.losses)}L
            {strategy.session_wins !== undefined &&
            strategy.session_losses !== undefined &&
            (strategy.session_wins > 0 || strategy.session_losses > 0)
              ? ` · 本轮 ${formatInt(strategy.session_wins)}W/${formatInt(strategy.session_losses)}L`
              : ""}
          </div>
        </div>
        <div>
          <div className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
            {strategy.session_net_pnl !== undefined ? "本轮盈亏" : "净盈亏"}
          </div>
          <div
            className={cn(
              "mt-1 font-mono text-lg font-semibold tabular-nums",
              pnlColorClass(
                strategy.session_net_pnl !== undefined
                  ? strategy.session_net_pnl
                  : strategy.net_pnl
              )
            )}
          >
            {formatUsd(
              strategy.session_net_pnl !== undefined
                ? strategy.session_net_pnl
                : strategy.net_pnl,
              { signed: true, decimals: 2 }
            )}
          </div>
          <div className={cn("font-mono text-[10px]", pnlColorClass(strategy.roi_pct))}>
            {strategy.session_net_pnl !== undefined
              ? `累计 ${formatUsd(strategy.net_pnl, { signed: true, decimals: 2 })}`
              : `ROI ${formatPct(strategy.roi_pct, { signed: true, decimals: 1 })}`}
          </div>
        </div>
      </div>

      <Progress value={bar} className="h-1" indicatorClassName="bg-cyan-500" />

      <div className="flex items-center justify-between gap-2 font-mono text-[10px] text-muted-foreground">
        <span>最近结算 {shortBj(strategy.last_settled_at_bj)}</span>
        {strategy.mode.toUpperCase() === "LIVE" ? (
          <span>预算 {formatPct(strategy.dynamic_weight_pct, { decimals: 1 })}</span>
        ) : (
          <span>纸盘影子</span>
        )}
      </div>
    </button>
  );
}

function BoardSection({
  title,
  hint,
  strategies,
  selectedId,
  onSelect,
}: {
  title: string;
  hint: string;
  strategies: StrategySummary[];
  selectedId?: string | null;
  onSelect: (id: string) => void;
}) {
  if (strategies.length === 0) return null;
  return (
    <section className="space-y-2.5">
      <div className="flex items-baseline justify-between gap-3">
        <h2 className="text-sm font-medium text-foreground">
          {title}
          <span className="ml-2 font-mono text-xs text-muted-foreground">
            {strategies.length}
          </span>
        </h2>
        <p className="text-[11px] text-muted-foreground">{hint}</p>
      </div>
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
        {strategies.map((strategy) => (
          <StrategyCard
            key={strategy.strategy_id}
            strategy={strategy}
            selected={selectedId === strategy.strategy_id}
            onSelect={onSelect}
          />
        ))}
      </div>
    </section>
  );
}

export function StrategyBoard({
  strategies,
  selectedId,
  onSelect,
}: {
  strategies: StrategySummary[];
  selectedId?: string | null;
  onSelect: (id: string) => void;
}) {
  const live = strategies.filter((s) => s.mode.toUpperCase() === "LIVE");
  const paper = strategies.filter((s) => s.mode.toUpperCase() !== "LIVE");
  return (
    <div className="space-y-5">
      <BoardSection
        title="实盘"
        hint="当前持仓会标成持仓中"
        strategies={live}
        selectedId={selectedId}
        onSelect={onSelect}
      />
      <BoardSection
        title="纸盘"
        hint="影子记账，不下真单"
        strategies={paper}
        selectedId={selectedId}
        onSelect={onSelect}
      />
    </div>
  );
}
