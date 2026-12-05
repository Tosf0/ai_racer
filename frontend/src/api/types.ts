/** API types - match the backend (backend/app.py, backend/jobs.py, backend/blocks.py). */

export type RunStatus = 'running' | 'done' | 'interrupted' | 'error' | 'stopped'

export interface EvalTrack {
  finished: boolean
  lap_time: number | null
  progress: number
  reason: string | null
  heldout: boolean
  traj: string | null
  /** counts for picking best_model (since v4; before: = !heldout) */
  selects?: boolean
  /** Autopilot Pro time of the same lap [s] and the gap to it (0.05 = 5 % slower) - since v4 */
  ref?: number | null
  gap?: number | null
}

export interface RunSummary {
  name: string
  status: RunStatus
  step: number
  total_steps: number
  fps: number
  eta_s: number | null
  /** training time without pauses */
  elapsed_s: number | null
  /** how long the training stood (computer asleep...), null = never */
  paused_s: number | null
  started: string | null
  updated: string | null
  corner_markers: boolean
  grip: number
  /** "fixed" | "grip" (speed-sensitive steering, since v3) */
  steer_mode: string
  n_envs: number | null
  train_tracks: string[]
  tracks: string[]
  heldout: string[]
  /** untrained tracks that still pick best_model (since v4) */
  validation: string[]
  best: Record<string, number | null>
  last_eval: { step: number; tracks: Record<string, EvalTrack> } | null
  n_evals: number
  models: string[]
  error: string | null
  migrated: boolean
  legacy: boolean
}

export interface SystemStats {
  cpu: number
  cpu_count: number
  ram_used: number
  ram_total: number
  gpu: { name: string; util: number; mem_used: number; mem_total: number } | null
  train_procs: number
  train_threads: number
  train_ram: number
}

export interface References {
  ready: boolean
  autopilot: Record<string, number>
  autopilot_pro: Record<string, number>
}

export interface TrackInfo {
  name: string
  location: string
  f1: boolean
}

export interface TrackList {
  tracks: string[]
  info: Record<string, TrackInfo>
}

export interface Corner {
  n: number
  entry_s: number
  length: number
  dir: number
  r: number
}

export interface TrackData {
  name: string
  length: number
  center: [number, number][]
  left: [number, number][]
  right: [number, number][]
  boards: [number, number, string][]
  corners: Corner[]
  racing_line: [number, number][]
}

export interface Entrant {
  id: string
  label: string
  note: string
  color_key: string
}

// ---------------------------------------------------------------------------
// Tasks and jobs
// ---------------------------------------------------------------------------
export type TaskKind = 'analysis' | 'race' | 'training'
export type JobStatus = 'queued' | 'running' | 'done' | 'error' | 'cancelled'

/** JSON Schema of the parameters (Pydantic) + the x-source / x-options extensions. */
export interface ParamSchema {
  type?: string
  title?: string
  description?: string
  default?: unknown
  minimum?: number
  maximum?: number
  minItems?: number
  items?: ParamSchema
  'x-source'?: 'runs' | 'tracks' | 'models' | 'race_entrants'
  'x-options'?: { value: unknown; label: string }[]
}

export interface ParamsSchema {
  title?: string
  type: 'object'
  properties: Record<string, ParamSchema>
  required?: string[]
}

export interface TaskInfo {
  id: string
  kind: TaskKind
  title: string
  description: string
  executor: 'inline' | 'process'
  params_schema: ParamsSchema
}

export interface JobInfo {
  id: string
  task: string
  kind: TaskKind
  params: Record<string, unknown>
  status: JobStatus
  progress: number
  message: string | null
  created: number
  started: number | null
  finished: number | null
  seconds: number | null
  error: string | null
  has_result: boolean
}

// ---------------------------------------------------------------------------
// Result blocks
// ---------------------------------------------------------------------------
export type ValueFormat = 'lap' | 'steps' | 'duration' | 'int' | 'float' | 'pct' | 'delta' | 'time' | 'text'

export interface MetricsBlock {
  type: 'metrics'
  title: string | null
  items: { label: string; value: unknown; format: ValueFormat; note: string | null }[]
}

export type Tone = 'purple' | 'green' | 'yellow' | 'good' | 'bad'

/** Cell: a value (formatted by the column) or an object from blocks.cell(...). */
export type Cell =
  | string
  | number
  | null
  | { value?: unknown; text?: string | null; tone?: Tone | null; muted?: boolean; strike?: boolean; suffix?: string | null }

export interface TableBlock {
  type: 'table'
  title: string | null
  columns: { key: string; label: string; format: ValueFormat }[]
  rows: (Record<string, Cell> & { group?: string; color_key?: string })[]
  collapsed: boolean
  empty: string
}

export interface Axis {
  label: string
  format: ValueFormat
  min: number | null
  max: number | null
}

export interface Series {
  label: string
  points: [number, number | null][]
  color_key: string
  group: string | null
  dashed: boolean
}

export interface LineChartBlock {
  type: 'line_chart'
  title: string
  subtitle: string | null
  x: Axis
  y: Axis
  series: Series[]
}

export interface BarListBlock {
  type: 'bar_list'
  title: string
  items: { label: string; value: number }[]
  empty: string
  /** "count" = a count (12×), otherwise a value format */
  format?: ValueFormat | 'count'
}

export interface NoteBlock {
  type: 'note'
  text: string
  tone: 'info' | 'warning' | 'error'
}

export interface MapSegment {
  label: string
  /** distance from the start [m] */
  from: number
  to: number
  /** centre line of the segment, world coordinates [m] */
  path: [number, number][]
  /** line across the track at the start of the segment: left and right edge */
  start: [[number, number], [number, number]]
}

export interface MapLayer {
  id: string
  label: string
  segments: MapSegment[]
}

export interface TrackMapBlock {
  type: 'track_map'
  title: string
  subtitle: string | null
  track: string
  layers: MapLayer[]
}

export interface Generation {
  kind: 'gen' | 'best'
  step: number | null
  finished: boolean
  lap_time: number | null
  progress: number
  end_reason: string
  end: { x: number; y: number; s: number }
  corner: string | null
  corner_n: number | null
  x: number[]
  y: number[]
  v: number[]
}

export interface LapReplayBlock {
  type: 'lap_replay'
  run: string
  track: string
  source: 'eval' | 'checkpoint'
  dt: number
  total_steps: number | null
  autopilot_ref: number | null
  generations: Generation[]
}

export interface RaceCar {
  id: string
  label: string
  color_key: string
  x: number[]
  y: number[]
  yaw: number[]
  v: number[]
  p: number[]
  off: number[]
  laps: { time: number; valid: boolean }[]
  finish: number | null
  dnf: string | null
  dnf_time: number | null
}

export interface RaceReplayBlock {
  type: 'race_replay'
  track: string
  laps: number
  grip: number
  dt: number
  steps: number
  autopilot_ref: number | null
  autopilot_pro_ref: number | null
  cars: RaceCar[]
}

export type Block =
  | MetricsBlock
  | TableBlock
  | LineChartBlock
  | BarListBlock
  | NoteBlock
  | LapReplayBlock
  | RaceReplayBlock
  | TrackMapBlock

export interface TaskResult {
  title: string
  subtitle: string | null
  blocks: Block[]
}
