<script setup lang="ts">
/**
 * Training: live run cards (from /api/live) + charts and tables from the "runs_recap" analysis.
 * The analysis is recomputed whenever a run changes or the autopilot reference times arrive.
 */
import { provide, ref, shallowRef, watch } from 'vue'
import { errorText, runJob } from '@/api/client'
import { live } from '@/api/live'
import type { TaskResult } from '@/api/types'
import ResultView from '@/blocks/ResultView.vue'
import RunCard from '@/components/RunCard.vue'
import { HIDDEN_GROUPS } from '@/lib/charts'
import { colorFor } from '@/lib/colors'
import { loadTrackList } from '@/lib/tracks'

const STORE_KEY = 'hiddenRuns'
const hidden = ref(new Set<string>(JSON.parse(localStorage.getItem(STORE_KEY) || '[]')))
provide(HIDDEN_GROUPS, hidden)

function toggle(name: string) {
  const s = new Set(hidden.value)
  if (s.has(name)) s.delete(name)
  else s.add(name)
  hidden.value = s
  localStorage.setItem(STORE_KEY, JSON.stringify([...s]))
}

const recap = shallowRef<TaskResult | null>(null)
const error = ref('')
let busy = false
let again = false

async function refreshRecap() {
  if (busy) { again = true; return } // a recompute is already running -> once more after it
  busy = true
  try {
    await loadTrackList() // track names in the titles
    const [, res] = await runJob('runs_recap', {})
    recap.value = res
    error.value = ''
  } catch (e) {
    error.value = errorText(e)
  } finally {
    busy = false
    if (again) { again = false; refreshRecap() }
  }
}

watch(() => [live.runsVersion, live.references.ready], () => { if (live.runsLoaded) refreshRecap() }, { immediate: true })
</script>

<template>
  <section>
    <div class="filter-row">
      <span class="label">Runs</span>
      <div class="chips">
        <button v-for="r in live.runs" :key="r.name" class="chip" :class="{ off: hidden.has(r.name) }" @click="toggle(r.name)">
          <span class="sw" :style="{ background: colorFor(r.name) }"></span>{{ r.name }}
        </button>
      </div>
      <span class="hint">click = hide / show in charts and tables</span>
    </div>

    <div class="cards">
      <div v-if="!live.runsLoaded" class="empty card">{{ live.connected ? 'Loading runs…' : 'Connecting to the server…' }}</div>
      <div v-else-if="!live.runs.length" class="empty card">No training yet. Run <code>train.py</code>.</div>
      <RunCard v-for="r in live.runs" :key="r.name" :run="r" />
    </div>

    <p v-if="error" class="msg err">{{ error }}</p>
    <ResultView v-if="recap" :result="recap" :show-header="false" />
  </section>
</template>
