/** Volání backendu. Všechny chyby jsou Error se srozumitelnou zprávou (česky). */
import type { Entrant, JobInfo, TaskInfo, TaskResult, TrackData, TrackList } from './types'

export class ApiError extends Error {
  status: number
  detail: unknown
  constructor(message: string, status: number, detail?: unknown) {
    super(message)
    this.status = status
    this.detail = detail
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let r: Response
  try {
    r = await fetch(url, init)
  } catch {
    throw new ApiError(
      `Server neodpověděl (${url.split('?')[0]}). Běží backend (python -m backend)? ` +
        'Případně požadavek zablokovalo rozšíření prohlížeče (blokátor reklam) – vypni ho pro localhost.',
      0,
    )
  }
  let body: any
  try {
    body = await r.json()
  } catch {
    throw new ApiError(`Server vrátil neplatnou odpověď (HTTP ${r.status}).`, r.status)
  }
  if (!r.ok) throw new ApiError(body?.error ?? r.statusText, r.status, body?.detail)
  return body as T
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: body === undefined ? undefined : JSON.stringify(body),
})

export const api = {
  tracks: () => request<TrackList>('/api/circuits'),
  track: (name: string) => request<TrackData>(`/api/circuits/${encodeURIComponent(name)}`),
  entrants: () => request<Entrant[]>('/api/race-entrants'),
  tasks: (kind?: string) => request<TaskInfo[]>(`/api/tasks${kind ? `?kind=${kind}` : ''}`),
  submit: (task: string, params: Record<string, unknown>) =>
    request<JobInfo>(`/api/tasks/${encodeURIComponent(task)}/jobs`, json('POST', params)),
  job: (id: string) => request<JobInfo>(`/api/jobs/${id}`),
  jobs: (q: { kind?: string; task?: string } = {}) =>
    request<JobInfo[]>(`/api/jobs?${new URLSearchParams(q as Record<string, string>)}`),
  result: (id: string) => request<TaskResult>(`/api/jobs/${id}/result`),
  cancel: (id: string) => request<JobInfo>(`/api/jobs/${id}`, { method: 'DELETE' }),
}

/** Popis chyby validace parametrů (422) do jedné věty. */
export function errorText(e: unknown): string {
  if (e instanceof ApiError && Array.isArray(e.detail)) {
    const parts = (e.detail as { loc: string[]; msg: string }[]).map((d) => `${d.loc.join('.')}: ${d.msg}`)
    return `${e.message} ${parts.join('; ')}`
  }
  return e instanceof Error ? e.message : String(e)
}

/**
 * Spustí úlohu a počká na výsledek. `onUpdate` dostává průběh (stav, %, zpráva) z živého proudu jobu.
 * Vrací [job, výsledek]; při chybě / zrušení vyhodí Error.
 */
export async function runJob(
  task: string,
  params: Record<string, unknown>,
  onUpdate?: (job: JobInfo) => void,
): Promise<[JobInfo, TaskResult]> {
  const job = await api.submit(task, params)
  onUpdate?.(job)
  const final = await followJob(job.id, onUpdate)
  return [final, await api.result(final.id)]
}

/** Sleduje běžící job (SSE) až do konce. */
export function followJob(id: string, onUpdate?: (job: JobInfo) => void): Promise<JobInfo> {
  return new Promise((resolve, reject) => {
    const es = new EventSource(`/api/jobs/${id}/stream`)
    es.addEventListener('job', (ev) => {
      const j = JSON.parse((ev as MessageEvent).data) as JobInfo
      onUpdate?.(j)
      if (j.status === 'done') {
        es.close()
        resolve(j)
      } else if (j.status === 'error' || j.status === 'cancelled') {
        es.close()
        reject(new Error(j.status === 'cancelled' ? 'Zrušeno.' : (j.error ?? 'Úloha selhala.')))
      }
    })
    es.onerror = () => {
      // spojení spadlo -> zkusíme stav zjistit přímo
      es.close()
      api.job(id).then((j) => (j.status === 'done' ? resolve(j) : reject(new Error('Spojení se serverem se přerušilo.'))), reject)
    }
  })
}
