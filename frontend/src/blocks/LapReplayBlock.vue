<script setup lang="ts">
/** Training evolution: all test laps of one run at once (trails, crash sites, car animation). */
import { computed, onActivated, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import type { Generation, LapReplayBlock } from '@/api/types'
import {
  animationLoop, drawCross, drawTag, drawTrackBase, fitCamera, fitCanvas, screenMapper, worldTransform,
  type Camera, type ToScreen,
} from '@/lib/canvas'
import { GRASS, INK } from '@/lib/colors'
import { fmtLap, fmtSteps } from '@/lib/format'
import { loadTrack, trackLabel, type PreparedTrack } from '@/lib/tracks'

const props = defineProps<{ block: LapReplayBlock }>()

// sequential blue scale: early generations darker, late ones lighter
const GEN_RAMP = ['#1757ac', '#1b64be', '#2370cd', '#257de0', '#338ced', '#519ced', '#6aabf1', '#84b9f3', '#9dc8f7', '#b6d5f8', '#cce3fd']
const BEST_COLOR = '#e76624'
const BEST_HINT = 'The model that training saved as the best. It is picked by ALL selecting test tracks together ' +
  '(first the number of finished tracks, then the mean gap to Autopilot Pro in % – before v4 the sum of times), ' +
  'not just by this track – so it need not be the fastest on this track.'

function rampColor(frac: number) {
  const x = Math.min(1, Math.max(0, frac)) * (GEN_RAMP.length - 1)
  const i = Math.floor(x)
  const j = Math.min(i + 1, GEN_RAMP.length - 1)
  const a = x - i
  const rgb = (h: string) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16))
  const A = rgb(GEN_RAMP[i])
  const B = rgb(GEN_RAMP[j])
  return `rgb(${A.map((v, k) => Math.round(v + (B[k] - v) * a)).join(',')})`
}

interface Gen extends Generation { color: string; short: string; path: Path2D }

const canvas = ref<HTMLCanvasElement>()
const track = shallowRef<PreparedTrack>()
const gens = shallowRef<Gen[]>([])
const error = ref('')
const t = ref(0)
const playing = ref(true)
const speed = ref(4)
const camera = ref<'full' | 'follow'>('full')
const zoom = ref(2.2)
const sel = ref<number | null>(null)
const opts = ref({ trails: true, crashes: true, cars: true, line: true })
const layer = document.createElement('canvas')
let layerKey = ''

const maxLen = computed(() => Math.max(1, ...gens.value.map((g) => g.x.length)))
const frame = () => Math.min(maxLen.value - 1, t.value / props.block.dt)
const focusIdx = () => sel.value ?? gens.value.length - 1 // without a selection it follows the best model (it is last)
const fastest = computed(() => gens.value.filter((g) => g.kind !== 'best' && g.finished)
  .reduce<Gen | null>((a, g) => (!a || g.lap_time! < a.lap_time! ? g : a), null))
const lastStep = computed(() => {
  const g = gens.value.filter((x) => x.kind !== 'best')
  return g.length ? fmtSteps(g[g.length - 1].step) : ''
})

function prepare() {
  const list = props.block.generations
  const nGen = list.filter((g) => g.kind !== 'best').length
  let k = 0
  gens.value = list.map((g) => {
    const frac = nGen > 1 ? k / (nGen - 1) : 1
    if (g.kind !== 'best') k++
    const path = new Path2D()
    path.moveTo(g.x[0], g.y[0])
    for (let i = 1; i < g.x.length; i++) path.lineTo(g.x[i], g.y[i])
    return { ...g, path, color: g.kind === 'best' ? BEST_COLOR : rampColor(frac),
      short: g.kind === 'best' ? 'saved best_model' : `${fmtSteps(g.step)} steps` }
  })
  t.value = 0
  sel.value = null
  playing.value = true
  layerKey = ''
}

function genState(g: Gen, f: number) {
  const n = g.x.length
  if (f >= n - 1) return { x: g.x[n - 1], y: g.y[n - 1], v: g.v[n - 1], ended: true }
  const i = Math.floor(f)
  const a = f - i
  return { x: g.x[i] + (g.x[i + 1] - g.x[i]) * a, y: g.y[i] + (g.y[i + 1] - g.y[i]) * a, v: g.v[i], ended: false }
}

/** Static layer: track + trails + crash sites (in the overview it is drawn only once). */
function drawStatic(ctx: CanvasRenderingContext2D, cam: Camera, W: number, H: number, dpr: number): ToScreen {
  const list = gens.value
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  ctx.fillStyle = GRASS
  ctx.fillRect(0, 0, W, H)
  const toScreen = drawTrackBase(ctx, track.value!, cam, W, H, dpr, opts.value.line)
  // order: best model at the bottom, then generations from the oldest, the selected one on top
  const rank = (i: number) => (i === sel.value ? 2 : list[i].kind === 'best' ? -1 : 0)
  const order = list.map((_, i) => i).sort((a, b) => rank(a) - rank(b) || a - b)
  if (opts.value.trails) {
    worldTransform(ctx, cam, W, H)
    ctx.lineJoin = 'round'
    ctx.lineCap = 'round'
    for (const i of order) {
      const g = list[i]
      ctx.globalAlpha = sel.value == null ? (g.kind === 'best' ? 0.95 : 0.55) : i === sel.value ? 1 : 0.12
      ctx.strokeStyle = g.color
      ctx.lineWidth = ((i === sel.value || g.kind === 'best' ? 2.5 : 1.5) * dpr) / cam.s
      ctx.stroke(g.path)
    }
    ctx.globalAlpha = 1
    ctx.setTransform(1, 0, 0, 1, 0, 0)
  }
  if (opts.value.crashes) {
    for (const i of order) {
      const g = list[i]
      if (g.finished) continue
      const [px, py] = toScreen(g.end.x, g.end.y)
      ctx.globalAlpha = sel.value == null || i === sel.value ? 1 : 0.25
      drawCross(ctx, px, py, 5 * dpr, dpr)
    }
    ctx.globalAlpha = 1
  }
  return toScreen
}

function draw() {
  const cv = canvas.value
  if (!cv) return
  const ctx = cv.getContext('2d')!
  const W = cv.width
  const H = cv.height
  const dpr = window.devicePixelRatio || 1
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  if (!track.value || !gens.value.length) {
    ctx.fillStyle = GRASS
    ctx.fillRect(0, 0, W, H)
    return
  }
  const list = gens.value
  const f = frame()
  let toScreen: ToScreen
  if (camera.value === 'full') {
    const cam = fitCamera(track.value, W, H, dpr, 110 * dpr) // space at the bottom for the legend
    const o = opts.value
    const key = [W, H, sel.value, o.trails, o.crashes, o.line, props.block.run, props.block.track].join('|')
    if (layerKey !== key) {
      layer.width = W
      layer.height = H
      drawStatic(layer.getContext('2d')!, cam, W, H, dpr)
      layerKey = key
    }
    ctx.drawImage(layer, 0, 0)
    toScreen = screenMapper(cam, W, H)
  } else {
    const st = genState(list[focusIdx()], f)
    toScreen = drawStatic(ctx, { cx: st.x, cy: st.y, s: zoom.value * dpr }, W, H, dpr)
  }

  // cars
  let running = 0
  let finished = 0
  let crashed = 0
  const fi = focusIdx()
  const order = list.map((_, i) => i).sort((a, b) => Number(a === fi) - Number(b === fi))
  for (const i of order) {
    const g = list[i]
    const st = genState(g, f)
    if (st.ended) {
      if (g.finished) finished++
      else crashed++
      continue
    }
    running++
    if (!opts.value.cars) continue
    const [px, py] = toScreen(st.x, st.y)
    ctx.globalAlpha = sel.value == null || i === sel.value ? 1 : 0.3
    ctx.fillStyle = g.color
    ctx.strokeStyle = INK.surface
    ctx.lineWidth = 2 * dpr
    ctx.beginPath()
    ctx.arc(px, py, (i === sel.value || g.kind === 'best' ? 6 : 4.5) * dpr, 0, Math.PI * 2)
    ctx.fill()
    ctx.stroke()
  }
  ctx.globalAlpha = 1

  // label of the followed generation
  const fg = list[fi]
  const fs = genState(fg, f)
  if (opts.value.cars && !fs.ended) {
    const [px, py] = toScreen(fs.x, fs.y)
    drawTag(ctx, `${fg.short} · ${Math.round(fs.v)} km/h`, px + 12 * dpr, py - 24 * dpr, fg.color, dpr)
  }

  // counter
  ctx.font = `600 ${12 * dpr}px system-ui, sans-serif`
  ctx.textAlign = 'left'
  ctx.textBaseline = 'top'
  const txt = `On track ${running}   ·   Finished ${finished}   ·   Off ${crashed}`
  const tw = ctx.measureText(txt).width
  ctx.fillStyle = 'rgba(11,11,11,.85)'
  ctx.fillRect(10 * dpr, 10 * dpr, tw + 20 * dpr, 26 * dpr)
  ctx.fillStyle = INK.text
  ctx.fillText(txt, 20 * dpr, 17 * dpr)
}

// --- controls ---
const scrub = computed({
  get: () => Math.floor(frame()),
  set: (v: number) => { t.value = v * props.block.dt; draw() },
})
function togglePlay() {
  if (!playing.value && frame() >= maxLen.value - 1) t.value = 0
  playing.value = !playing.value
}
function onWheel(e: WheelEvent) {
  e.preventDefault()
  if (camera.value === 'full') camera.value = 'follow'
  zoom.value = Math.min(30, Math.max(0.3, zoom.value * Math.pow(1.15, -Math.sign(e.deltaY))))
  draw()
}
function select(i: number) {
  sel.value = sel.value === i ? null : i
  draw()
}

// --- lifecycle ---
let stopLoop = () => {}
const resize = () => { if (canvas.value) { fitCanvas(canvas.value); layerKey = ''; draw() } }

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
    if (frame() >= maxLen.value - 1) {
      t.value = (maxLen.value - 1) * props.block.dt
      playing.value = false
    }
    draw()
  })
})
onBeforeUnmount(() => {
  stopLoop()
  window.removeEventListener('resize', resize)
})
onActivated(resize)
watch(() => props.block, load)
watch([camera, opts], draw, { deep: true })
</script>

<template>
  <div class="replay">
    <div class="card stage">
      <div class="stage-head">
        <div>
          <div class="stage-title">{{ block.run }} · {{ trackLabel(block.track) }}</div>
          <div class="stage-sub">
            {{ block.source === 'eval' ? 'test laps saved during training' : 'saved model checkpoints driven again' }}
          </div>
        </div>
        <div class="race-clock">{{ fmtLap(t) }}</div>
      </div>
      <div class="canvas-wrap">
        <canvas ref="canvas" @wheel="onWheel"></canvas>
        <div v-if="error" class="stage-empty">{{ error }}</div>
        <div class="canvas-legend">
          <div class="ramp" :style="{ background: `linear-gradient(90deg, ${GEN_RAMP.join(',')})` }"></div>
          <div class="ends"><span>first attempts</span><span>{{ lastStep }} steps</span></div>
          <div class="row"><span :style="{ width: '12px', height: '3px', background: BEST_COLOR, borderRadius: '2px' }"></span>saved best_model</div>
          <div class="row"><span class="x">×</span>run ended without finishing (went off / stopped)</div>
        </div>
      </div>
      <div class="controls">
        <button class="btn-icon" :title="playing ? 'Pause' : 'Play'" @click="togglePlay">{{ playing ? '❚❚' : '▶' }}</button>
        <input v-model.number="scrub" type="range" min="0" :max="maxLen - 1" aria-label="Time">
        <select v-model.number="speed" aria-label="Playback speed">
          <option v-for="s in [2, 4, 8, 16]" :key="s" :value="s">{{ s }}×</option>
        </select>
        <select v-model="camera" aria-label="Camera">
          <option value="full">Whole track</option>
          <option value="follow">Camera: selected generation</option>
        </select>
      </div>
      <div class="controls">
        <label><input v-model="opts.trails" type="checkbox"> trails of all laps</label>
        <label><input v-model="opts.crashes" type="checkbox"> crash sites</label>
        <label><input v-model="opts.cars" type="checkbox"> cars (animation)</label>
        <label><input v-model="opts.line" type="checkbox"> racing line (when zoomed in)</label>
      </div>
    </div>

    <aside class="card">
      <h3 class="section">Test laps</h3>
      <div class="gen-list">
        <div v-for="(g, i) in gens" :key="i" class="gen-row" :class="{ sel: sel === i }"
          :title="g.kind === 'best' ? BEST_HINT : undefined" @click="select(i)">
          <span class="sw" :style="{ background: g.color }"></span>
          <span>{{ g.short }}{{ g.kind === 'best' ? ' ⓘ' : '' }}</span>
          <span v-if="g.finished" class="res ok">
            <span v-if="g === fastest" title="fastest lap on this track" style="color: var(--warning)">★ </span>{{ fmtLap(g.lap_time) }}
          </span>
          <span v-else class="res">{{ g.end_reason }} at {{ (g.progress * 100).toFixed(0) }} %{{ g.corner_n ? ` · T${g.corner_n}` : '' }}</span>
        </div>
      </div>
    </aside>
  </div>
</template>
