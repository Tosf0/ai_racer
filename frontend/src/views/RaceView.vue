<script setup lang="ts">
/** Race: form (track, laps, weather, drivers) -> the "race" task on the backend -> replay of the result. */
import { computed, onMounted, ref, shallowRef, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { api, errorText, runJob } from '@/api/client'
import { live } from '@/api/live'
import type { Entrant, JobInfo, TaskResult } from '@/api/types'
import ResultView from '@/blocks/ResultView.vue'
import JobProgress from '@/components/JobProgress.vue'
import TrackSelect from '@/components/TrackSelect.vue'
import { colorFor } from '@/lib/colors'

const route = useRoute()
const router = useRouter()
const WEATHER = [{ value: 1.0, label: 'Dry' }, { value: 0.85, label: 'Damp' }, { value: 0.7, label: 'Wet' }]

const track = ref((route.query.track as string) || 'Spa')
const laps = ref(1)
const grip = ref(1.0)
const entrants = ref<Entrant[]>([])
const chosen = ref<string[] | null>(null) // null = not chosen yet -> default selection
const job = ref<JobInfo | null>(null)
const result = shallowRef<TaskResult | null>(null)
const error = ref('')
const busy = computed(() => job.value?.status === 'queued' || job.value?.status === 'running')

/** Default drivers: both autopilots + the best_model of every run. */
const selected = computed(() =>
  chosen.value ?? entrants.value.filter((e) => e.id.startsWith('autopilot') || e.id.endsWith('/best_model')).map((e) => e.id))

function toggle(id: string) {
  const s = selected.value
  chosen.value = s.includes(id) ? s.filter((x) => x !== id) : [...s, id]
}

async function loadEntrants() {
  try {
    entrants.value = await api.entrants()
    if (chosen.value) chosen.value = chosen.value.filter((id) => entrants.value.some((e) => e.id === id))
  } catch (e) {
    error.value = errorText(e)
  }
}

async function start() {
  if (!selected.value.length) { error.value = 'Pick at least one driver.'; return }
  error.value = ''
  try {
    const params = { track: track.value, laps: laps.value, grip: grip.value, entrants: selected.value }
    const [, res] = await runJob('race', params, (j) => (job.value = j))
    result.value = res
  } catch (e) {
    error.value = errorText(e)
  }
}

onMounted(async () => {
  await loadEntrants()
  if (route.query.go) {
    router.replace({ query: { ...route.query, go: undefined } })
    start()
  }
})
watch(() => live.runsVersion, loadEntrants) // new model -> new driver
</script>

<template>
  <section class="layout-aside">
    <aside class="card setup">
      <h2>New race</h2>
      <label class="field">Track <TrackSelect v-model="track" /></label>
      <div class="field-row">
        <label class="field">Laps <input v-model.number="laps" type="number" min="1" max="10"></label>
        <label class="field">Weather
          <select v-model.number="grip"><option v-for="w in WEATHER" :key="w.value" :value="w.value">{{ w.label }}</option></select>
        </label>
      </div>
      <div class="field">
        <span>Drivers</span>
        <div class="checklist">
          <label v-for="e in entrants" :key="e.id" class="check">
            <input type="checkbox" :checked="selected.includes(e.id)" @change="toggle(e.id)">
            <span class="sw" :style="{ background: colorFor(e.color_key) }"></span>{{ e.label }}<small>{{ e.note }}</small>
          </label>
        </div>
      </div>
      <button class="btn-primary" :disabled="busy" @click="start">Start race</button>
      <JobProgress :job="job" :error="error" />
      <p class="hint">The cars drive as “ghosts” – they don't collide. The whole race is computed first, then replayed.</p>
    </aside>

    <div>
      <ResultView v-if="result" :result="result" />
      <div v-else class="card empty">{{ busy ? 'Simulating the race…' : 'Pick drivers on the left and start the race.' }}</div>
    </div>
  </section>
</template>
