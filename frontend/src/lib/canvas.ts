/** Shared drawing of the track on a canvas (race and training evolution). World coordinates in metres, y axis up. */
import type { PreparedTrack } from './tracks'

export interface Camera {
  s: number // pixels per metre
  cx: number
  cy: number
}

export type ToScreen = (x: number, y: number) => [number, number]

/** Camera on the whole track. padBottom = space at the bottom that should stay free (e.g. for the legend). */
export function fitCamera(t: PreparedTrack, W: number, H: number, dpr: number, padBottom = 0): Camera {
  const [x0, y0, x1, y1] = t.bbox
  const pad = 30 * dpr
  const s = Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad - padBottom) / (y1 - y0))
  return { s, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 - padBottom / (2 * s) }
}

export function worldTransform(ctx: CanvasRenderingContext2D, cam: Camera, W: number, H: number) {
  ctx.setTransform(cam.s, 0, 0, -cam.s, W / 2 - cam.cx * cam.s, H / 2 + cam.cy * cam.s)
}

export const screenMapper = (cam: Camera, W: number, H: number): ToScreen =>
  (x, y) => [W / 2 + (x - cam.cx) * cam.s, H / 2 - (y - cam.cy) * cam.s]

/** Track, start/finish, braking boards and optionally the racing line. Returns the world -> screen mapping. */
export function drawTrackBase(
  ctx: CanvasRenderingContext2D, t: PreparedTrack, cam: Camera, W: number, H: number, dpr: number, showLine = false,
): ToScreen {
  const s = cam.s
  const toScreen = screenMapper(cam, W, H)
  worldTransform(ctx, cam, W, H)
  if (t.avgWidth * s < 10 * dpr) {
    // overview: the track would be too thin -> a bold band
    ctx.lineJoin = 'round'
    ctx.strokeStyle = '#3b3d42'
    ctx.lineWidth = (9 * dpr) / s
    ctx.stroke(t.centerPath)
  } else {
    ctx.fillStyle = '#3b3d42'
    ctx.fill(t.ring, 'evenodd')
    ctx.strokeStyle = '#d8d8d8'
    ctx.lineWidth = Math.max(0.6, 1.2 * dpr) / s
    ctx.stroke(t.edgeL)
    ctx.stroke(t.edgeR)
    if (showLine && t.racingPath) {
      // racing line (Autopilot Pro) - only when zoomed in, otherwise it blends into the track
      ctx.setLineDash([(6 * dpr) / s, (5 * dpr) / s])
      ctx.strokeStyle = 'rgba(231,231,231,0.55)'
      ctx.lineWidth = (1.5 * dpr) / s
      ctx.stroke(t.racingPath)
      ctx.setLineDash([])
    }
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  // start / finish
  const [ax, ay] = toScreen(...t.left[0])
  const [bx, by] = toScreen(...t.right[0])
  const segs = 8
  ctx.lineWidth = Math.max(3 * dpr, 1.5 * s)
  for (let k = 0; k < segs; k++) {
    ctx.strokeStyle = k % 2 ? '#fff' : '#111'
    ctx.beginPath()
    ctx.moveTo(ax + (bx - ax) * (k / segs), ay + (by - ay) * (k / segs))
    ctx.lineTo(ax + (bx - ax) * ((k + 1) / segs), ay + (by - ay) * ((k + 1) / segs))
    ctx.stroke()
  }
  // braking boards (only when zoomed in)
  if (s > 1.2 * dpr) {
    ctx.font = `700 ${11 * dpr}px system-ui, sans-serif`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    for (const [x, y, txt] of t.boards) {
      const [px, py] = toScreen(x, y)
      if (px < -20 || py < -20 || px > W + 20 || py > H + 20) continue
      ctx.fillStyle = '#f5f5f5'
      ctx.fillRect(px - 7 * dpr, py - 8 * dpr, 14 * dpr, 16 * dpr)
      ctx.fillStyle = '#111'
      ctx.fillText(txt, px, py + dpr)
    }
  }
  return toScreen
}

/** Red cross (end of a run / DNF). */
export function drawCross(ctx: CanvasRenderingContext2D, px: number, py: number, r: number, dpr: number) {
  for (const [col, w] of [['#0b0b0b', 5 * dpr], ['#dc3c3d', 2.5 * dpr]] as const) {
    ctx.strokeStyle = col
    ctx.lineWidth = w
    ctx.beginPath()
    ctx.moveTo(px - r, py - r)
    ctx.lineTo(px + r, py + r)
    ctx.moveTo(px + r, py - r)
    ctx.lineTo(px - r, py + r)
    ctx.stroke()
  }
}

/** Label with a coloured stripe (car name tag). */
export function drawTag(ctx: CanvasRenderingContext2D, text: string, lx: number, ly: number, color: string, dpr: number,
  alpha = 1): { w: number; h: number } {
  ctx.font = `600 ${11 * dpr}px system-ui, sans-serif`
  const w = ctx.measureText(text).width + 12 * dpr
  const h = 18 * dpr
  ctx.globalAlpha = alpha
  ctx.fillStyle = 'rgba(11,11,11,.85)'
  ctx.fillRect(lx, ly, w, h)
  ctx.fillStyle = color
  ctx.fillRect(lx, ly, 3 * dpr, h)
  ctx.fillStyle = '#efefef'
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, lx + 8 * dpr, ly + h / 2)
  ctx.globalAlpha = 1
  return { w, h }
}

/** Canvas at screen resolution. Returns [W, H, dpr]. */
export function fitCanvas(canvas: HTMLCanvasElement): [number, number, number] {
  const r = canvas.getBoundingClientRect()
  const dpr = window.devicePixelRatio || 1
  canvas.width = Math.max(1, Math.round(r.width * dpr))
  canvas.height = Math.max(1, Math.round(r.height * dpr))
  return [canvas.width, canvas.height, dpr]
}

/** Playback loop: `tick(dtSeconds)` is called every frame. Returns a function that stops it. */
export function animationLoop(tick: (dt: number) => void): () => void {
  let last: number | null = null
  let id = 0
  const loop = (ts: number) => {
    if (last != null) tick((ts - last) / 1000)
    last = ts
    id = requestAnimationFrame(loop)
  }
  id = requestAnimationFrame(loop)
  return () => cancelAnimationFrame(id)
}
