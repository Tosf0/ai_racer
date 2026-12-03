/** Tracks: list with labels + geometry prepared for drawing (Path2D). */
import { reactive } from 'vue'
import { api } from '@/api/client'
import type { TrackData, TrackInfo } from '@/api/types'

export const trackStore = reactive({ ids: [] as string[], info: {} as Record<string, TrackInfo>, loaded: false })

let listPromise: Promise<string[]> | null = null
export function loadTrackList(): Promise<string[]> {
  listPromise ??= api.tracks().then((j) => {
    trackStore.ids = j.tracks
    trackStore.info = j.info
    trackStore.loaded = true
    return j.tracks
  })
  return listPromise
}

export const trackName = (id: string) => trackStore.info[id]?.name || id
export const trackLabel = (id: string) =>
  trackStore.info[id]?.location ? `${trackName(id)} (${trackStore.info[id].location})` : trackName(id)

/** Groups for <select>: current F1 tracks and the others, alphabetically by name. */
export function trackGroups(ids: string[] = trackStore.ids) {
  const byName = (a: string, b: string) => trackName(a).localeCompare(trackName(b), 'cs')
  return [
    { label: 'Formula 1 · 2026 calendar', ids: ids.filter((t) => trackStore.info[t]?.f1).sort(byName) },
    { label: 'Other tracks', ids: ids.filter((t) => !trackStore.info[t]?.f1).sort(byName) },
  ].filter((g) => g.ids.length)
}

export interface PreparedTrack extends TrackData {
  ring: Path2D
  edgeL: Path2D
  edgeR: Path2D
  centerPath: Path2D
  racingPath: Path2D | null
  avgWidth: number
  bbox: [number, number, number, number]
}

function loopPath(pts: [number, number][], path = new Path2D()): Path2D {
  path.moveTo(pts[0][0], pts[0][1])
  for (let i = 1; i < pts.length; i++) path.lineTo(pts[i][0], pts[i][1])
  path.closePath()
  return path
}

const cache = new Map<string, Promise<PreparedTrack>>()
export function loadTrack(name: string): Promise<PreparedTrack> {
  if (!cache.has(name)) {
    cache.set(
      name,
      api.track(name).then((t) => {
        const ring = new Path2D()
        loopPath(t.left, ring)
        loopPath(t.right, ring)
        const widths = t.left.map((p, i) => Math.hypot(p[0] - t.right[i][0], p[1] - t.right[i][1]))
        const xs = t.center.map((p) => p[0])
        const ys = t.center.map((p) => p[1])
        return {
          ...t,
          ring,
          edgeL: loopPath(t.left),
          edgeR: loopPath(t.right),
          centerPath: loopPath(t.center),
          racingPath: t.racing_line?.length ? loopPath(t.racing_line) : null,
          avgWidth: widths.reduce((a, b) => a + b, 0) / widths.length,
          bbox: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)],
        }
      }),
    )
  }
  const p = cache.get(name)!
  p.catch(() => cache.delete(name))
  return p
}
