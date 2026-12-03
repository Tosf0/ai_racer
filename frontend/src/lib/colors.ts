/**
 * Colours: categorical palette (dark mode, validated for colour-blind readers) in a fixed order.
 *
 * A colour belongs to a run, not to its position, and the browser remembers it -> a run has the same
 * colour everywhere. Assignment: syncColors() receives the runs that exist. A run keeps its colour
 * unless another existing run has it; a new run gets the first free one. Deleted / archived runs
 * free their colour, so up to the palette size (8) no colour repeats. Only with more than 8 runs
 * must a colour be shared - the oldest run gets it (the least likely to be compared).
 */
import { reactive, toRaw } from 'vue'

export const SERIES = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263']
export const FIXED: Record<string, string> = { autopilot: '#9c9c9c', autopilot_pro: '#e7e7e7' }
export const INK = { text: '#efefef', text2: '#9c9c9c', grid: '#303030', axis: '#474747', surface: '#191919' }
export const GRASS = '#13201a'

const STORE_KEY = 'runColors'
/** key -> index in SERIES. Reactive: after syncColors the templates repaint. */
const slots: Record<string, number> = reactive(load())

function load(): Record<string, number> {
  try {
    const raw = JSON.parse(localStorage.getItem(STORE_KEY) || '{}')
    return Object.fromEntries(
      Object.entries(raw).filter(([, v]) => Number.isInteger(v) && (v as number) >= 0 && (v as number) < SERIES.length),
    ) as Record<string, number>
  } catch {
    return {}
  }
}

function save() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(slots))
  } catch {
    /* ignore */
  }
}

/** Least used colour among `used` (with a free palette = the first free one). */
function freeSlot(used: number[]): number {
  const count = SERIES.map((_, i) => used.filter((u) => u === i).length)
  return count.indexOf(Math.min(...count))
}

/**
 * Assign colours to the existing runs and forget runs that no longer exist.
 * `keys` from oldest to newest (when a colour has to be shared, the older run gets it).
 */
export function syncColors(keys: string[]) {
  const active = keys.filter((k) => !(k in FIXED))
  const taken: number[] = []
  const keep: string[] = []
  // 1) runs that have a colour no other existing run has -> keep it (newest first)
  for (const k of [...active].reverse()) {
    const s = slots[k]
    if (s !== undefined && !taken.includes(s)) {
      taken.push(s)
      keep.push(k)
    }
  }
  // 2) the rest (new or colliding) -> first free colour
  const next: Record<string, number> = {}
  for (const k of keep) next[k] = slots[k]
  for (const k of active) {
    if (k in next) continue
    next[k] = freeSlot(Object.values(next))
  }
  for (const k of Object.keys(slots)) if (!(k in next)) delete slots[k]
  Object.assign(slots, next)
  save()
}

export function colorFor(key: string): string {
  if (key in FIXED) return FIXED[key]
  if (!(key in slots)) {
    // unknown key (the run list has not arrived yet) -> first free colour; syncColors may fix it later
    // write outside reactivity - otherwise the component would re-render in the middle of its own render
    toRaw(slots)[key] = freeSlot(Object.values(toRaw(slots)))
    save()
  }
  return SERIES[slots[key]]
}
