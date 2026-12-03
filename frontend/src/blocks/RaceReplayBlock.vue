<script setup lang="ts">
/** Race replay: canvas with the cars, standings (tower) and results. The whole race is computed on the server. */
import { computed, onActivated, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import type { RaceCar, RaceReplayBlock } from '@/api/types'
import { animationLoop, drawCross, drawTrackBase, fitCamera, fitCanvas, type Camera } from '@/lib/canvas'
import { colorFor, GRASS, INK } from '@/lib/colors'
import { fmtLap } from '@/lib/format'
import { loadTrack, type PreparedTrack } from '@/lib/tracks'

const props = defineProps<{ block: RaceReplayBlock }>()

interface Car extends RaceCar { color: string; lapEnds: number[] }
interface Row {
  c: Car; idx: number; s: CarState; finished: boolean; lapsDone: number
  lastLap: { time: number; valid: boolean } | null; dnf: boolean; offFor: number; gap: number
}
interface CarState { x: number; y: number; yaw: number; v: number; p: number; off: number }

const canvas = ref<HTMLCanvasElement>()
const track = shallowRef<PreparedTrack>()
const error = ref('')
const t = ref(0) // race time in s
const playing = ref(true)
const speed = ref(4)
const camera = ref('full') // full | leader | car:<i>
const zoom = ref(2.2)
const showLine = ref(true)
const tower = shallowRef<Row[]>([])
const ended = ref(false)

let cars: Car[] = []
let leaderP = new Float64Array(0)
let lastTower = 0

function prepare() {
  const d = props.block
  cars = d.cars.map((c) => {
    let acc = 0
    return { ...c, color: colorFor(c.color_key), lapEnds: c.laps.map((l) => (acc += l.time)) }
  })
  // "leader" progress: for every step the max. distance driven of all cars (for computing the gap in seconds)
  leaderP = new Float64Array(d.steps)
  for (let i = 0; i < d.steps; i++) {
    let m = -Infinity
    for (const c of cars) if (c.dnf_time == null || i * d.dt < c.dnf_time) m = Math.max(m, c.p[i])
    leaderP[i] = i ? Math.max(m, leaderP[i - 1]) : m
  }
  t.value = 0
  playing.value = true
  ended.value = false
  if (!['full', 'leader'].includes(camera.value)) camera.value = 'full'
}

const frame = () => Math.min(props.block.steps - 1, t.value / props.block.dt)

function carState(c: Car, f: number): CarState {
  const i = Math.floor(f)
  const j = Math.min(i + 1, c.x.length - 1)
  const a = f - i
  let dy = c.yaw[j] - c.yaw[i]
  if (dy > Math.PI) dy -= 2 * Math.PI
  if (dy < -Math.PI) dy += 2 * Math.PI
  return {
    x: c.x[i] + (c.x[j] - c.x[i]) * a, y: c.y[i] + (c.y[j] - c.y[i]) * a, yaw: c.yaw[i] + dy * a,
    v: c.v[i], p: c.p[i] + (c.p[j] - c.p[i]) * a, off: c.off[i],
  }
}

function standings(): Row[] {
  const d = props.block
  const f = frame()
  const tt = t.value
  const rows: Row[] = cars.map((c, idx) => {
    const s = carState(c, f)
    const lapsDone = c.lapEnds.filter((e) => e <= tt + 1e-9).length
    let offFor = 0 // how long the car has been continuously off track
    for (let i = Math.floor(f); i >= 0 && c.off[i]; i--) offFor += d.dt
    return {
      c, idx, s, lapsDone, offFor, gap: 0,
      finished: c.finish != null && tt >= c.finish,
      lastLap: lapsDone ? c.laps[lapsDone - 1] : null,
      dnf: c.dnf_time != null && tt >= c.dnf_time,
    }
  })
  // order: finished (by time) -> running (by distance driven) -> DNF (whoever got further is higher)
  const group = (r: Row) => (r.finished ? 0 : r.dnf ? 2 : 1)
  rows.sort((a, b) => group(a) - group(b) || (group(a) === 0 ? a.c.finish! - b.c.finish! : b.s.p - a.s.p))
  const winner = rows.find((r) => r.finished)
  for (const r of rows) {
    if (r.finished && winner) r.gap = r.c.finish! - winner.c.finish!
    else {
      // when the leader was at the point where this car is now -> gap in seconds
      let lo = 0
      let hi = Math.floor(f)
      while (lo < hi) {
        const m = (lo + hi) >> 1
        if (leaderP[m] < r.s.p) lo = m + 1
        else hi = m
      }
      r.gap = tt - lo * d.dt
    }
  }
  return rows
}

function draw() {
  const cv = canvas.value
  if (!cv) return
  const ctx = cv.getContext('2d')!
  const W = cv.width
  const H = cv.height
  const dpr = window.devicePixelRatio || 1
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  ctx.fillStyle = GRASS
  ctx.fillRect(0, 0, W, H)
  const tr = track.value
  if (!tr) return
  const f = frame()
  const rows = standings()
  const states = cars.map((c) => carState(c, f))
  let cam: Camera
  if (camera.value === 'full') cam = fitCamera(tr, W, H, dpr)
  else {
    const idx = camera.value.startsWith('car:') ? +camera.value.slice(4) : rows[0].idx
    cam = { cx: states[idx].x, cy: states[idx].y, s: zoom.value * dpr }
  }
  const s = cam.s
  const toScreen = drawTrackBase(ctx, tr, cam, W, H, dpr, showLine.value)

  // cars (leader last = on top)
  const labels: { px: number; py: number; c: Car; dnf: boolean }[] = []
  for (const r of [...rows].reverse()) {
    const st = states[r.idx]
    const c = r.c
    const [px, py] = toScreen(st.x, st.y)
    if (r.dnf) {
      // retired: a dimmed car with a cross where it stopped
      ctx.globalAlpha = 0.45
      ctx.fillStyle = c.color
      ctx.strokeStyle = INK.surface
      ctx.lineWidth = 2 * dpr
      ctx.beginPath(); ctx.arc(px, py, 5 * dpr, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
      ctx.globalAlpha = 1
      drawCross(ctx, px, py, 6 * dpr, dpr)
      labels.push({ px, py, c, dnf: true })
      continue
    }
    const bodyL = 5.6 * s
    const bodyW = 2.0 * s
    ctx.save()
    ctx.translate(px, py)
    ctx.rotate(-st.yaw)
    ctx.fillStyle = c.color
    ctx.strokeStyle = INK.surface
    ctx.lineWidth = 2 * dpr
    ctx.beginPath()
    if (bodyL > 14 * dpr) {
      ctx.moveTo(bodyL / 2, -bodyW * 0.3); ctx.lineTo(bodyL / 2, bodyW * 0.3)
      ctx.lineTo(-bodyL / 2, bodyW / 2); ctx.lineTo(-bodyL / 2, -bodyW / 2); ctx.closePath()
      ctx.fill(); ctx.stroke()
    } else {
      const rr = 6 * dpr
      ctx.arc(0, 0, rr, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
      ctx.strokeStyle = '#fff'
      ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(rr * 1.6, 0); ctx.stroke()
    }
    ctx.restore()
    if (st.off) {
      ctx.strokeStyle = '#fbb315'
      ctx.lineWidth = 2 * dpr
      ctx.beginPath(); ctx.arc(px, py, 11 * dpr, 0, Math.PI * 2); ctx.stroke()
    }
    labels.push({ px, py, c, dnf: false })
  }

  // name tags - leader on top, the next ones below it when they would overlap
  ctx.font = `600 ${11 * dpr}px system-ui, sans-serif`
  const placed: { x: number; y: number; w: number; h: number }[] = []
  for (const { px, py, c, dnf } of labels.reverse()) {
    const text = dnf ? `${c.label} · DNF` : c.label
    const h = 18 * dpr
    const w = ctx.measureText(text).width + 10 * dpr
    const lx = px + 12 * dpr
    let ly = py - 22 * dpr
    const hit = () => placed.some((p) => lx < p.x + p.w && lx + w > p.x && ly < p.y + p.h && ly + h > p.y)
    for (let k = 0; k < 24 && hit(); k++) ly += h + 2 * dpr
    placed.push({ x: lx, y: ly, w, h })
    if (ly - (py - 22 * dpr) > 1) {
      // a thin line from a moved name tag to the car
      ctx.strokeStyle = c.color
      ctx.lineWidth = dpr
      ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(lx, ly + h / 2); ctx.stroke()
    }
    ctx.globalAlpha = dnf ? 0.6 : 1
    ctx.fillStyle = 'rgba(11,11,11,.85)'
    ctx.fillRect(lx, ly, w, h)
    ctx.fillStyle = c.color
    ctx.fillRect(lx, ly, 3 * dpr, h)
    ctx.fillStyle = INK.text
    ctx.textAlign = 'left'
    ctx.textBaseline = 'middle'
    ctx.fillText(text, lx + 7 * dpr, ly + h / 2)
    ctx.globalAlpha = 1
  }

  const now = performance.now()
  if (!playing.value || now - lastTower > 120) {
    // standings are enough ~8x per second
    lastTower = now
    tower.value = rows
  }
}

// --- controls ---
const scrub = computed({
  get: () => Math.floor(frame()),
  set: (v: number) => { t.value = v * props.block.dt; draw() },
})
function togglePlay() {
  if (!playing.value && frame() >= props.block.steps - 1) t.value = 0
  playing.value = !playing.value
}
function onWheel(e: WheelEvent) {
  e.preventDefault()
  if (camera.value === 'full') camera.value = 'leader'
  zoom.value = Math.min(30, Math.max(0.3, zoom.value * Math.pow(1.15, -Math.sign(e.deltaY))))
  draw()
}
const focusIdx = computed(() => (camera.value.startsWith('car:') ? +camera.value.slice(4) : tower.value[0]?.idx))

function towerGap(r: Row, k: number) {
  if (r.dnf) return 'DNF'
  if (k === 0) return r.finished ? fmtLap(r.c.finish) : 'Leader'
  return r.gap < 0.0005 ? '+0.000' : `+${r.gap.toFixed(3)}`
}
const lapOf = (r: Row) => {
  const L = props.block.laps
  return r.finished ? `${L}/${L}` : `${Math.min(r.lapsDone + 1, L)}/${L}`
}

const results = computed(() => {
  if (!ended.value) return []
  const best = (c: Car) => {
    const v = c.laps.filter((l) => l.valid).map((l) => l.time)
    return v.length ? Math.min(...v) : null
  }
  return [...cars]
    .sort((a, b) => (a.finish ?? Infinity) - (b.finish ?? Infinity) || b.p[b.p.length - 1] - a.p[a.p.length - 1])
    .map((c) => ({ c, best: best(c) }))
})

// --- lifecycle ---
let stopLoop = () => {}
const resize = () => { if (canvas.value) { fitCanvas(canvas.value); draw() } }

async function load() {
  prepare()
  error.value = ''
  try {
    track.value = await loadTrack(props.block.track)
  } catch (e) {
    error.value = (e as Error).message
  }
  resize()
}

onMounted(() => {
  load()
  window.addEventListener('resize', resize)
  stopLoop = animationLoop((dt) => {
    if (!playing.value || !track.value) return
    t.value += dt * speed.value
    if (frame() >= props.block.steps - 1) {
      t.value = (props.block.steps - 1) * props.block.dt
      playing.value = false
      ended.value = true
    }
    draw()
  })
})
onBeforeUnmount(() => {
  stopLoop()
  window.removeEventListener('resize', resize)
})
watch(() => props.block, load)
onActivated(resize) // the page in KeepAlive came back -> the canvas had zero size
watch([camera, showLine], draw)
</script>

<template>
  <div class="replay">
    <div class="card stage">
      <div class="stage-head">
        <div class="stage-sub">mouse wheel = zoom · click a driver in the standings = camera on them</div>
        <div class="race-clock">{{ fmtLap(t) }}</div>
      </div>
      <div class="canvas-wrap">
        <canvas ref="canvas" @wheel="onWheel"></canvas>
        <div v-if="error" class="stage-empty">{{ error }}</div>
      </div>
      <div class="controls">
        <button class="btn-icon" :title="playing ? 'Pause' : 'Play'" @click="togglePlay">{{ playing ? '❚❚' : '▶' }}</button>
        <input v-model.number="scrub" type="range" min="0" :max="block.steps - 1" aria-label="Race time">
        <select v-model.number="speed" aria-label="Playback speed">
          <option v-for="s in [1, 2, 4, 8, 16]" :key="s" :value="s">{{ s }}×</option>
        </select>
        <select v-model="camera" aria-label="Camera">
          <option value="full">Whole track</option>
          <option value="leader">Camera: leader</option>
          <option v-for="(c, i) in cars" :key="c.id" :value="`car:${i}`">Camera: {{ c.label }}</option>
        </select>
        <label><input v-model="showLine" type="checkbox"> racing line</label>
      </div>
    </div>

    <aside class="card">
      <h2>Standings</h2>
      <div class="tower">
        <template v-for="(r, k) in tower" :key="r.idx">
          <div v-if="r.dnf" class="tower-row dnf-row" @click="camera = `car:${r.idx}`">
            <span class="pos">{{ k + 1 }}</span><span class="bar" :style="{ background: r.c.color }"></span>
            <span class="name">{{ r.c.label }}<span class="flag dnf">DNF</span></span><span class="gap">DNF</span>
            <span class="info">{{ r.c.dnf }} · lap {{ lapOf(r) }}</span><span class="info2">{{ fmtLap(r.c.dnf_time) }}</span>
          </div>
          <div v-else class="tower-row" :class="{ focus: r.idx === focusIdx && camera !== 'full' }" @click="camera = `car:${r.idx}`">
            <span class="pos">{{ k + 1 }}</span><span class="bar" :style="{ background: r.c.color }"></span>
            <span class="name">{{ r.c.label }}
              <span v-if="r.finished" class="flag fin">FINISH</span>
              <span v-else-if="r.s.off" class="flag off">OFF {{ r.offFor.toFixed(1) }} s</span>
            </span>
            <span class="gap">{{ towerGap(r, k) }}</span>
            <span class="info">lap {{ lapOf(r) }} · {{ r.finished ? '–' : `${Math.round(r.s.v)} km/h` }}</span>
            <span class="info2">{{ r.lastLap ? `${fmtLap(r.lastLap.time)}${r.lastLap.valid ? '' : '*'}` : '–' }}</span>
          </div>
        </template>
      </div>
      <div v-if="results.length" class="results">
        <h3 class="section">Results</h3>
        <table>
          <thead><tr><th>#</th><th>Driver</th><th>Total</th><th>Best lap</th></tr></thead>
          <tbody>
            <tr v-for="(r, i) in results" :key="r.c.id">
              <td>{{ i + 1 }}</td>
              <td><span :style="{ color: r.c.color }">●</span> {{ r.c.label }}</td>
              <td v-if="r.c.finish != null">{{ fmtLap(r.c.finish) }}</td>
              <td v-else>DNF <span class="muted">({{ r.c.dnf }})</span></td>
              <td>{{ fmtLap(r.best) }}</td>
            </tr>
          </tbody>
        </table>
        <p v-if="block.autopilot_ref && block.laps === 1 && block.grip === 1" class="hint">
          Dry reference lap: Autopilot {{ fmtLap(block.autopilot_ref) }}<template v-if="block.autopilot_pro_ref">,
            Autopilot Pro {{ fmtLap(block.autopilot_pro_ref) }}</template>
        </p>
        <p class="hint">* = invalid lap (the car went off track)</p>
      </div>
    </aside>
  </div>
</template>
