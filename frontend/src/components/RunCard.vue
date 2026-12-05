<script setup lang="ts">
import { computed } from 'vue'
import { live } from '@/api/live'
import type { RunSummary } from '@/api/types'
import { colorFor } from '@/lib/colors'
import { fmtDur, fmtInt, fmtLap, plural } from '@/lib/format'
import { trackLabel, trackName } from '@/lib/tracks'

const props = defineProps<{ run: RunSummary }>()

const STATUS: Record<string, string> = {
  running: 'Running', done: '✔ Done', interrupted: '■ Interrupted', error: '✖ Error', stopped: '■ Stopped',
}
const r = computed(() => props.run)
const pct = computed(() => (r.value.total_steps ? Math.min(1, r.value.step / r.value.total_steps) : 0))
const trainTxt = computed(() => {
  const t = r.value.train_tracks
  return t.length > 4 ? `${t.length} tracks` : t.map(trackName).join(', ')
})

function delta(t: number | null | undefined, ref: number | undefined) {
  if (t == null || ref == null) return null
  const d = t - ref
  return { good: d <= 0, text: `${d <= 0 ? '▼' : '▲'} ${d > 0 ? '+' : '−'}${Math.abs(d).toFixed(2)} s`, ref }
}
// untrained tracks: "validation" ones pick best_model too, the rest are a pure test
const validation = computed(() => r.value.heldout.filter((t) => r.value.validation.includes(t)))
const testOnly = computed(() => r.value.heldout.filter((t) => !r.value.validation.includes(t)))
const heldTitle = (t: string) => (r.value.validation.includes(t)
  ? ' – untrained track, counts for picking best_model'
  : ' – untrained track, test only')
const best = computed(() => r.value.tracks.map((t) => ({
  t,
  held: r.value.heldout.includes(t),
  v: r.value.best[t] ?? null,
  deltas: [
    { who: 'autopilot', d: delta(r.value.best[t], live.references.autopilot[t]) },
    { who: 'Pro', d: delta(r.value.best[t], live.references.autopilot_pro[t]) },
  ].filter((x) => x.d),
})))
</script>

<template>
  <article class="card run-card" :style="{ '--run-color': colorFor(r.name) }">
    <div class="run-head">
      <span class="run-name">{{ r.name }}</span>
      <span class="badge" :class="r.status">{{ STATUS[r.status] ?? r.status }}</span>
      <span class="tags">
        <span class="tag">boards {{ r.corner_markers ? 'ON' : 'OFF' }}</span>
        <span v-if="r.steer_mode === 'grip'" class="tag" title="speed-sensitive steering (full lock = 1.5x the available grip)">grip steering</span>
        <span v-if="r.grip !== 1" class="tag">grip {{ r.grip }}</span>
        <span v-if="r.train_tracks.length" class="tag" :title="r.train_tracks.join(', ')">
          {{ r.train_tracks.length }} {{ plural(r.train_tracks.length, 'track', 'tracks') }}</span>
        <span v-if="r.n_envs" class="tag">{{ r.n_envs }} simulations</span>
      </span>
    </div>
    <div class="run-tracks">
      <span :title="r.train_tracks.map(trackName).join(', ')"><b>Training:</b> {{ trainTxt }}</span>
      <span v-if="validation.length" title="untrained, but they count for picking best_model">
        <b>Validation*:</b> {{ validation.map(trackName).join(', ') }}</span>
      <span v-if="testOnly.length"><b>Test only*:</b> {{ testOnly.map(trackName).join(', ') }}</span>
    </div>
    <div v-if="r.legacy" class="hint">Old log format – details will show up once the training finishes.</div>
    <div class="progress"><i :style="{ width: `${(pct * 100).toFixed(1)}%` }"></i></div>
    <div class="run-meta">
      <div class="stat"><div class="k">Steps (M)</div>
        <div class="v">{{ (r.step / 1e6).toFixed(2) }} <span class="muted" style="font-size: 12px">/ {{ +(r.total_steps / 1e6).toFixed(1) }}</span></div></div>
      <div class="stat" :title="r.status === 'running' ? 'over the last minute' : 'average over the active training time'"><div class="k">Speed</div>
        <div class="v">{{ fmtInt(r.fps) }} <span class="muted" style="font-size: 12px">steps/s</span></div></div>
      <div class="stat"><div class="k">{{ r.status === 'running' ? 'Remaining' : 'Took' }}</div>
        <div class="v">{{ fmtDur(r.status === 'running' ? r.eta_s : r.elapsed_s) }}</div>
        <div v-if="r.paused_s" class="muted" style="font-size: 11px"
          title="the training stood this long (computer asleep or the process suspended) - not counted in the time">
          + {{ fmtDur(r.paused_s) }} paused</div></div>
    </div>
    <div v-if="r.error" class="run-error">{{ r.error.split('\n').slice(-3).join('\n') }}</div>
    <div class="best">
      <div class="muted" style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em">Best lap (standing start)</div>
      <div v-for="b in best" :key="b.t" class="best-row">
        <span class="muted" :title="trackLabel(b.t) + (b.held ? heldTitle(b.t) : '')">{{ trackName(b.t) }}{{ b.held ? ' *' : '' }}</span>
        <span class="t" :class="{ none: b.v == null }">{{ b.v == null ? 'not finished yet' : fmtLap(b.v) }}</span>
        <span class="deltas">
          <span v-for="x in b.deltas" :key="x.who" class="delta" :class="x.d!.good ? 'good' : 'bad'"
            :title="`difference against: ${x.who} (${fmtLap(x.d!.ref)})`">{{ x.d!.text }} vs {{ x.who }}</span>
        </span>
      </div>
    </div>
  </article>
</template>
