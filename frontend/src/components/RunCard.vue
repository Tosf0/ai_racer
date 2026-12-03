<script setup lang="ts">
import { computed } from 'vue'
import { live } from '@/api/live'
import type { RunSummary } from '@/api/types'
import { colorFor } from '@/lib/colors'
import { fmtDur, fmtInt, fmtLap, plural } from '@/lib/format'
import { trackLabel, trackName } from '@/lib/tracks'

const props = defineProps<{ run: RunSummary }>()

const STATUS: Record<string, string> = {
  running: 'Běží', done: '✔ Dokončeno', interrupted: '■ Přerušeno', error: '✖ Chyba', stopped: '■ Zastaveno',
}
const r = computed(() => props.run)
const pct = computed(() => (r.value.total_steps ? Math.min(1, r.value.step / r.value.total_steps) : 0))
const trainTxt = computed(() => {
  const t = r.value.train_tracks
  return t.length > 4 ? `${t.length} tratí` : t.map(trackName).join(', ')
})

function delta(t: number | null | undefined, ref: number | undefined) {
  if (t == null || ref == null) return null
  const d = t - ref
  return { good: d <= 0, text: `${d <= 0 ? '▼' : '▲'} ${d > 0 ? '+' : '−'}${Math.abs(d).toFixed(2)} s`, ref }
}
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
        <span class="tag">tabule {{ r.corner_markers ? 'ZAP' : 'VYP' }}</span>
        <span v-if="r.grip !== 1" class="tag">grip {{ r.grip }}</span>
        <span v-if="r.train_tracks.length" class="tag" :title="r.train_tracks.join(', ')">
          {{ r.train_tracks.length }} {{ plural(r.train_tracks.length, 'trať', 'tratě', 'tratí') }}</span>
        <span v-if="r.n_envs" class="tag">{{ r.n_envs }} simulací</span>
      </span>
    </div>
    <div class="run-tracks">
      <span :title="r.train_tracks.map(trackName).join(', ')"><b>Trénink:</b> {{ trainTxt }}</span>
      <span v-if="r.heldout.length"><b>Jen test*:</b> {{ r.heldout.map(trackName).join(', ') }}</span>
    </div>
    <div v-if="r.legacy" class="hint">Starý formát záznamu – podrobnosti se ukážou, až trénink doběhne.</div>
    <div class="progress"><i :style="{ width: `${(pct * 100).toFixed(1)}%` }"></i></div>
    <div class="run-meta">
      <div class="stat"><div class="k">Kroky (mil.)</div>
        <div class="v">{{ (r.step / 1e6).toFixed(2) }} <span class="muted" style="font-size: 12px">/ {{ +(r.total_steps / 1e6).toFixed(1) }}</span></div></div>
      <div class="stat"><div class="k">Rychlost</div>
        <div class="v">{{ fmtInt(r.fps) }} <span class="muted" style="font-size: 12px">kr/s</span></div></div>
      <div class="stat"><div class="k">{{ r.status === 'running' ? 'Zbývá' : 'Trvalo' }}</div>
        <div class="v">{{ fmtDur(r.status === 'running' ? r.eta_s : r.elapsed_s) }}</div></div>
    </div>
    <div v-if="r.error" class="run-error">{{ r.error.split('\n').slice(-3).join('\n') }}</div>
    <div class="best">
      <div class="muted" style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em">Nejlepší kolo (z místa)</div>
      <div v-for="b in best" :key="b.t" class="best-row">
        <span class="muted" :title="trackLabel(b.t) + (b.held ? ' – netrénovaná trať, jen test' : '')">{{ trackName(b.t) }}{{ b.held ? ' *' : '' }}</span>
        <span class="t" :class="{ none: b.v == null }">{{ b.v == null ? 'zatím nedojel' : fmtLap(b.v) }}</span>
        <span class="deltas">
          <span v-for="x in b.deltas" :key="x.who" class="delta" :class="x.d!.good ? 'good' : 'bad'"
            :title="`rozdíl proti: ${x.who} (${fmtLap(x.d!.ref)})`">{{ x.d!.text }} vs {{ x.who }}</span>
        </span>
      </div>
    </div>
  </article>
</template>
