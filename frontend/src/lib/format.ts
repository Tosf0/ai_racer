import type { ValueFormat } from '@/api/types'

const ok = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

export function fmtLap(s: unknown): string {
  if (!ok(s)) return '–'
  const sign = s < 0 ? '-' : ''
  s = Math.abs(s)
  const m = Math.floor((s as number) / 60)
  return `${sign}${m}:${((s as number) - m * 60).toFixed(3).padStart(6, '0')}`
}

export function fmtDur(s: unknown): string {
  if (!ok(s)) return '–'
  const t = Math.max(0, Math.round(s))
  const h = Math.floor(t / 3600)
  const m = Math.floor((t % 3600) / 60)
  return h ? `${h} h ${String(m).padStart(2, '0')} min` : m ? `${m} min` : `${t} s`
}

export function fmtSteps(n: unknown): string {
  if (!ok(n)) return '–'
  if (n === 0) return '0'
  return n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 1 : 2)} M` : `${Math.round(n / 1e3)} k`
}
export const fmtInt = (n: unknown) => (ok(n) ? Math.round(n).toLocaleString('en-US') : '–')

export function fmtDelta(d: unknown): string {
  if (!ok(d)) return '–'
  return `${d > 0 ? '+' : d < 0 ? '−' : '±'}${Math.abs(d).toFixed(2)} s`
}

/** Format a value by the format from the backend blocks (see backend/blocks.py). */
export function formatValue(v: unknown, format: ValueFormat): string {
  if (v == null) return '–'
  switch (format) {
    case 'lap': return fmtLap(v)
    case 'steps': return fmtSteps(v)
    case 'duration': return fmtDur(v)
    case 'int': return fmtInt(v)
    case 'float': return ok(v) ? v.toFixed(2) : String(v)
    case 'pct': return ok(v) ? `${(v * 100).toFixed(0)} %` : String(v)
    case 'delta': return fmtDelta(v)
    case 'time': return ok(v) ? (Math.abs(v) >= 60 ? fmtLap(v) : v.toFixed(3)) : String(v)
    default: return String(v)
  }
}

export const plural = (n: number, one: string, many: string) =>
  n === 1 ? one : many
