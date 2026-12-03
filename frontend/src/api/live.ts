/** Živá data ze serveru (jeden EventSource /api/live pro celou aplikaci). */
import { reactive } from 'vue'
import type { JobInfo, References, RunSummary, SystemStats } from './types'

export const live = reactive({
  connected: false,
  system: null as SystemStats | null,
  runs: [] as RunSummary[],
  runsVersion: -1,
  runsLoaded: false,
  references: { ready: false, autopilot: {}, autopilot_pro: {} } as References,
  jobs: [] as JobInfo[],
})

let es: EventSource | null = null

export function startLive() {
  if (es) return
  es = new EventSource('/api/live')
  const on = <T>(name: string, fn: (data: T) => void) =>
    es!.addEventListener(name, (ev) => fn(JSON.parse((ev as MessageEvent).data)))
  es.onopen = () => (live.connected = true)
  es.onerror = () => (live.connected = false) // EventSource se znovu připojí sám
  on<SystemStats>('system', (d) => (live.system = d))
  on<{ version: number; runs: RunSummary[] }>('runs', (d) => {
    live.runs = d.runs
    live.runsVersion = d.version
    live.runsLoaded = true
  })
  on<References>('references', (d) => (live.references = d))
  on<JobInfo[]>('jobs', (d) => (live.jobs = d))
}
