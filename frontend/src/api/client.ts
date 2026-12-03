/** Backend calls. All errors are an Error with an understandable message. */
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
      `The server did not respond (${url.split('?')[0]}). Is the backend running (python -m backend)? ` +
        'Or a browser extension (ad blocker) blocked the request – turn it off for localhost.',
      0,
    )
  }
  let body: any
  try {
    body = await r.json()
  } catch {
    throw new ApiError(`The server returned an invalid response (HTTP ${r.status}).`, r.status)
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

/** Description of a parameter validation error (422) in one sentence. */
export function errorText(e: unknown): string {
  if (e instanceof ApiError && Array.isArray(e.detail)) {
    const parts = (e.detail as { loc: string[]; msg: string }[]).map((d) => `${d.loc.join('.')}: ${d.msg}`)
    return `${e.message} ${parts.join('; ')}`
  }
  return e instanceof Error ? e.message : String(e)
}

/**
 * Start a task and wait for the result. `onUpdate` receives the progress (status, %, message) from the job's live stream.
 * Returns [job, result]; throws an Error on failure / cancellation.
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

/** Follow a running job (SSE) until the end. */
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
        reject(new Error(j.status === 'cancelled' ? 'Cancelled.' : (j.error ?? 'The task failed.')))
      }
    })
    es.onerror = () => {
      // the connection dropped -> find out the status directly
      es.close()
      api.job(id).then((j) => (j.status === 'done' ? resolve(j) : reject(new Error('The connection to the server was lost.'))), reject)
    }
  })
}
