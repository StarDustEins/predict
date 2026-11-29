import { useState, type ReactNode } from "react"
import { ChartNoAxesCombined, Table2 } from "lucide-react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"

export function ChartCard({ title, description, chart, table, label }: {
  title: string
  description: string
  chart: ReactNode
  table: ReactNode
  label: string
}) {
  const [showTable, setShowTable] = useState(false)
  return (
    <Card className="min-w-0 gap-0 overflow-hidden py-0">
      <CardHeader className="flex flex-row items-start justify-between gap-4 px-5 py-5">
        <div>
          <CardTitle className="text-base">{title}</CardTitle>
          <CardDescription className="mt-1.5 leading-5">{description}</CardDescription>
        </div>
        <Button
          variant="outline"
          size="sm"
          className="shrink-0"
          aria-pressed={showTable}
          aria-label={`${showTable ? "显示图表" : "显示数据表"}：${title}`}
          onClick={() => setShowTable((visible) => !visible)}
        >
          {showTable ? <ChartNoAxesCombined /> : <Table2 />}
          <span className="hidden sm:inline">{showTable ? "图表" : "数据表"}</span>
        </Button>
      </CardHeader>
      <CardContent className="px-3 pb-4">
        {showTable
          ? <div className="max-h-[340px] overflow-auto px-2">{table}</div>
          : <div role="img" aria-label={label}>{chart}</div>}
      </CardContent>
    </Card>
  )
}
