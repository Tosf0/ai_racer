<script setup lang="ts">
/** Map of the track with coloured segments (e.g. sectors), a switch between layers and a list of the segments. */
import { computed, onActivated, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import type { MapSegment, TrackMapBlock } from '@/api/types'
import { drawTrackBase, fitCamera, fitCanvas, worldTransform } from '@/lib/canvas'
import { GRASS, INK, SERIES } from '@/lib/colors'
import { loadTrack, trackLabel, type PreparedTrack } from '@/lib/tracks'

const props = defineProps<{ block: TrackMapBlock }>()

const canvas = ref<HTMLCanvasElement>()
const track = shallowRef<PreparedTrack>()
const error = ref('')
const layerId = ref(props.block.layers[0]?.id ?? '')
const hover = ref<number | null>(null)

const layer = computed(() => props.block.layers.find((l) => l.id === layerId.value) ?? props.block.layers[0])
const segments = computed(() => layer.value?.segments ?? [])
// colours repeat after SERIES.length segments; neighbours always differ - including the last and the first
// segment, which meet at the finish line (if they would match, the last one takes the next colour)
const colorOf = (i: number) => {
  const n = segments.value.length
  const k = i % SERIES.length
  return SERIES[i === n - 1 && n > 1 && k === 0 ? 1 : k]
}
const showNames = computed(() => segments.value.length <= 4)
const pill = (i: number, s: MapSegment) => (showNames.value ? s.label : String(i + 1))
const km = (m: number) => (m / 1000).toFixed(2)

function draw() {
  const cv = canvas.value
  if (!cv) return
  const ctx = cv.getContext('2d')!
  const [W, H, dpr] = [cv.width, cv.height, window.devicePixelRatio || 1]
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  ctx.fillStyle = GRASS
  ctx.fillRect(0, 0, W, H)
  const t = track.value
  if (!t) return
  const cam = fitCamera(t, W, H, dpr)
  const toScreen = drawTrackBase(ctx, t, cam, W, H, dpr)

  // coloured segments on top of the track (a bold band, a bit narrower than the track)
  worldTransform(ctx, cam, W, H)
  ctx.lineCap = 'butt'
  ctx.lineJoin = 'round'
  ctx.lineWidth = Math.max(t.avgWidth * 0.7, (7 * dpr) / cam.s)
  segments.value.forEach((s, i) => {
    if (s.path.length < 2) return
    const p = new Path2D()
    p.moveTo(s.path[0][0], s.path[0][1])
    for (let k = 1; k < s.path.length; k++) p.lineTo(s.path[k][0], s.path[k][1])
    ctx.globalAlpha = hover.value == null || hover.value === i ? 0.92 : 0.25
    ctx.strokeStyle = colorOf(i)
    ctx.stroke(p)
  })
  ctx.globalAlpha = 1
  ctx.setTransform(1, 0, 0, 1, 0, 0)

  // boundaries between the segments (a line across the track)
  ctx.strokeStyle = '#fff'
  ctx.lineWidth = 2.5 * dpr
  ctx.lineCap = 'round'
  for (const s of segments.value) {
    const [ax, ay] = toScreen(...s.start[0])
    const [bx, by] = toScreen(...s.start[1])
    const ex = (bx - ax) * 0.5 // the line sticks out of the track on both sides, so it is visible in the overview too
    const ey = (by - ay) * 0.5
    ctx.beginPath()
    ctx.moveTo(ax - ex, ay - ey)
    ctx.lineTo(bx + ex, by + ey)
    ctx.stroke()
  }

  // labels in the middle of the segments
  ctx.font = `700 ${12 * dpr}px system-ui, sans-serif`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  segments.value.forEach((s, i) => {
    const [mx, my] = s.path[Math.floor(s.path.length / 2)]
    const [px, py] = toScreen(mx, my)
    const text = pill(i, s)
    const w = Math.max(22 * dpr, ctx.measureText(text).width + 12 * dpr)
    ctx.globalAlpha = hover.value == null || hover.value === i ? 1 : 0.35
    ctx.fillStyle = 'rgba(11,11,11,.9)'
    ctx.fillRect(px - w / 2, py - 10 * dpr, w, 20 * dpr)
    ctx.fillStyle = colorOf(i)
    ctx.fillRect(px - w / 2, py + 7 * dpr, w, 3 * dpr)
    ctx.fillStyle = INK.text
    ctx.fillText(text, px, py - dpr)
  })
  ctx.globalAlpha = 1
}

const resize = () => { if (canvas.value) { fitCanvas(canvas.value); draw() } }

async function load() {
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
})
onBeforeUnmount(() => window.removeEventListener('resize', resize))
onActivated(resize)
watch(() => props.block, () => { layerId.value = props.block.layers[0]?.id ?? ''; load() })
watch([layerId, hover], draw)
</script>

<template>
  <div class="replay">
    <div class="card stage">
      <div class="stage-head">
        <div>
          <div class="stage-title">{{ block.title }} · {{ trackLabel(block.track) }}</div>
          <div v-if="block.subtitle" class="stage-sub">{{ block.subtitle }}</div>
        </div>
        <div v-if="block.layers.length > 1" class="controls">
          <button v-for="l in block.layers" :key="l.id" class="chip" :class="{ off: l.id !== layerId }"
            @click="layerId = l.id">{{ l.label }}</button>
        </div>
      </div>
      <div class="canvas-wrap map">
        <canvas ref="canvas"></canvas>
        <div v-if="error" class="stage-empty">{{ error }}</div>
      </div>
    </div>

    <aside class="card">
      <h3 class="section">{{ layer?.label }}</h3>
      <div class="gen-list">
        <div v-for="(s, i) in segments" :key="i" class="gen-row" :class="{ sel: hover === i }"
          @mouseenter="hover = i" @mouseleave="hover = null">
          <span class="sw" :style="{ background: colorOf(i) }"></span>
          <span>{{ showNames ? s.label : `${i + 1} · ${s.label}` }}</span>
          <span class="res">km {{ km(s.from) }} – {{ km(s.to) }}</span>
        </div>
      </div>
    </aside>
  </div>
</template>
