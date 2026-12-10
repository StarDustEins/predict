"use client";

import * as React from "react";
import { cn } from "@/lib/utils";
import { Sparkline } from "@/components/charts/sparkline";
import { Skeleton } from "@/components/ui/skeleton";

interface StatTileProps {
  /** 卡片标签（简体中文） */
  label: string;
  icon?: React.ComponentType<{ className?: string; strokeWidth?: number }>;
  loading?: boolean;
  /** 主数值节点（大号、等宽数字） */
  children: React.ReactNode;
  /** 辅助指标行（delta、对比维度等） */
  sub?: React.ReactNode;
  /** 可选迷你趋势序列 */
  spark?: number[];
  sparkColor?: string;
  className?: string;
}

/**
 * 量化终端统计卡片：标签 + 大数字 + 辅助指标 + 可选 sparkline。
 * 桌面端多列网格中的最小单元，窄屏自动折行。
 */
export function StatTile({
  label,
  icon: Icon,
  loading = false,
  children,
  sub,
  spark,
  sparkColor,
  className,
}: StatTileProps) {
  return (
    <div
      className={cn(
        "flex flex-col justify-between gap-2 rounded-xl border border-border bg-card p-3.5",
        "shadow-[0_1px_2px_rgba(0,0,0,0.04)] transition-colors duration-150 hover:border-border/80 hover:bg-accent/25 dark:shadow-none",
        className
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium text-muted-foreground">
          {label}
        </span>
        {Icon && (
          <Icon className="h-3.5 w-3.5 text-muted-foreground/80" strokeWidth={1.75} />
        )}
      </div>

      {loading ? (
        <div className="space-y-1.5">
          <Skeleton className="h-6 w-20" />
          <Skeleton className="h-3 w-28" />
        </div>
      ) : (
        <>
          <div className="font-mono text-[22px] leading-7 font-semibold tracking-tight tabular-nums text-foreground">
            {children}
          </div>
          {sub && (
            <div className="truncate font-mono text-[10.5px] tabular-nums text-muted-foreground">
              {sub}
            </div>
          )}
        </>
      )}

      {spark && spark.length > 1 && !loading && (
        <Sparkline data={spark} height={26} color={sparkColor} />
      )}
    </div>
  );
}
