const numberFormatters = new Map<number, Intl.NumberFormat>()

export function formatNumber(value: number | null | undefined, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—"
  let formatter = numberFormatters.get(digits)
  if (!formatter) {
    formatter = new Intl.NumberFormat("zh-CN", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    })
    numberFormatters.set(digits, formatter)
  }
  return formatter.format(value)
}

export function formatSigned(value: number | null | undefined, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—"
  const sign = value > 0 ? "+" : value < 0 ? "−" : ""
  return `${sign}${formatNumber(Math.abs(value), digits)}`
}

export function formatUsdc(value: number | null | undefined, digits = 2, signed = false) {
  const formatted = signed ? formatSigned(value, digits) : formatNumber(value, digits)
  return formatted === "—" ? formatted : `${formatted} USDC`
}

export function formatPercent(value: number | null | undefined, digits = 1, signed = false) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—"
  return `${signed ? formatSigned(value * 100, digits) : formatNumber(value * 100, digits)}%`
}

export function formatPrice(value: number | null | undefined) {
  return value === null || value === undefined || !Number.isFinite(value)
    ? "—"
    : `${formatNumber(value * 100, 2)}¢`
}

export function formatTime(value: number | string | null | undefined, includeSeconds = false) {
  if (!value) return "—"
  const date = typeof value === "number" ? new Date(value) : new Date(value)
  if (Number.isNaN(date.getTime())) return "—"
  return new Intl.DateTimeFormat("zh-CN", {
    timeZone: "Asia/Shanghai",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: includeSeconds ? "2-digit" : undefined,
    hour12: false,
  }).format(date)
}

export function formatFullTime(value: number | string | null | undefined) {
  const formatted = formatTime(value, true)
  return formatted === "—" ? formatted : `${formatted} UTC+8`
}

export function formatAxisTime(value: number) {
  return new Intl.DateTimeFormat("zh-CN", {
    timeZone: "Asia/Shanghai",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(new Date(value))
}
