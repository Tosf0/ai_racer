/**
 * Barvy: kategorická paleta (tmavý režim) v pevném pořadí. Barva patří klíči (běhu), ne jeho pořadí,
 * a pamatuje si ji prohlížeč -> jeden běh má všude a napořád stejnou barvu.
 */
export const SERIES = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263']
export const FIXED: Record<string, string> = { autopilot: '#9c9c9c', autopilot_pro: '#e7e7e7' }
export const INK = { text: '#efefef', text2: '#9c9c9c', grid: '#303030', axis: '#474747', surface: '#191919' }
export const GRASS = '#13201a'

const STORE_KEY = 'runColors'
const map: Record<string, number> = load()

function load(): Record<string, number> {
  try {
    return JSON.parse(localStorage.getItem(STORE_KEY) || '{}')
  } catch {
    return {}
  }
}

export function colorFor(key: string): string {
  if (key in FIXED) return FIXED[key]
  if (!(key in map)) {
    map[key] = Object.keys(map).length % SERIES.length
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(map))
    } catch {
      /* nic */
    }
  }
  return SERIES[map[key]]
}
