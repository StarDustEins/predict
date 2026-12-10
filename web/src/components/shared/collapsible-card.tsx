"use client";

import * as React from "react";
import { ChevronDown } from "lucide-react";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { cn } from "@/lib/utils";

interface CollapsibleCardProps {
  title: React.ReactNode;
  description?: React.ReactNode;
  /** 头部右侧附加内容（链接、计数徽章等），不参与折叠点击。 */
  headerExtra?: React.ReactNode;
  /** 头部左侧附加内容（图标等），与折叠按钮一起响应点击。 */
  titleIcon?: React.ReactNode;
  defaultOpen?: boolean;
  contentClassName?: string;
  children: React.ReactNode;
}

/** 可折叠卡片：默认收起，点击标题展开明细内容。 */
export function CollapsibleCard({
  title,
  description,
  headerExtra,
  titleIcon,
  defaultOpen = false,
  contentClassName,
  children,
}: CollapsibleCardProps) {
  const [open, setOpen] = React.useState(defaultOpen);

  return (
    <Card>
      <CardHeader className="flex-row items-center justify-between gap-3">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          className="flex min-w-0 cursor-pointer items-center gap-2 text-left"
        >
          {titleIcon}
          <ChevronDown
            className={cn(
              "h-4 w-4 shrink-0 text-muted-foreground transition-transform duration-200",
              open && "rotate-180"
            )}
            strokeWidth={1.75}
          />
          <div className="min-w-0">
            <CardTitle>{title}</CardTitle>
            {description ? (
              <CardDescription className="mt-1">{description}</CardDescription>
            ) : null}
          </div>
        </button>
        {headerExtra ? (
          <div className="flex shrink-0 items-center gap-2">{headerExtra}</div>
        ) : null}
      </CardHeader>
      {open ? (
        <CardContent className={contentClassName}>{children}</CardContent>
      ) : null}
    </Card>
  );
}
