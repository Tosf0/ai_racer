<script setup lang="ts">
/**
 * Analyses: catalogue of "analysis" tasks from the backend, a form from their schema, start and result.
 * A new analysis on the backend shows up here by itself - nothing is added here.
 */
import { computed, onMounted, ref, shallowRef, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { api, errorText, followJob } from '@/api/client'
import { live } from '@/api/live'
import type { JobInfo, TaskInfo, TaskResult } from '@/api/types'
import ResultView from '@/blocks/ResultView.vue'
import JobProgress from '@/components/JobProgress.vue'
import ParamsForm from '@/components/ParamsForm.vue'
import { fmtSteps } from '@/lib/format'

const route = useRoute()
const router = useRouter()
const tasks = ref<TaskInfo[]>([])
const params = ref<Record<string, any>>({})
const job = ref<JobInfo | null>(null)
const result = shallowRef<TaskResult | null>(null)
const error = ref('')

const taskId = computed(() => (route.params.task as string) || tasks.value[0]?.id)
const task = computed(() => tasks.value.find((t) => t.id === taskId.value))
const history = computed(() => live.jobs.filter((j) => j.task === taskId.value).slice(0, 15))
const busy = computed(() => job.value?.status === 'queued' || job.value?.status === 'running')

/** Parameters from the URL (?run=...&track=...) -> form. Arrays as a repeated parameter (?runs=a&runs=b). */
function paramsFromQuery(t: TaskInfo) {
  const out: Record<string, any> = {}
  for (const [k, s] of Object.entries(t.params_schema.properties)) {
    const q = route.query[k]
    if (q == null) continue
    if (s.type === 'array') out[k] = ([] as any[]).concat(q)
    else if (s.type === 'integer' || s.type === 'number') out[k] = Number(q)
    else if (s.type === 'boolean') out[k] = q === '1' || q === 'true'
    else out[k] = String(q)
  }
  return out
}

async function start() {
  if (!task.value) return
  error.value = ''
  try {
    job.value = await api.submit(task.value.id, params.value)
    await show(job.value)
  } catch (e) {
    error.value = errorText(e)
  }
}

/** Show a job: follows a running one to the end, loads the result of a finished one. */
async function show(j: JobInfo) {
  job.value = j
  result.value = null
  error.value = ''
  try {
    if (j.status === 'queued' || j.status === 'running') j = await followJob(j.id, (u) => (job.value = u))
    if (j.status === 'done') result.value = await api.result(j.id)
    else if (j.status === 'error') error.value = j.error ?? 'The task failed.'
  } catch (e) {
    error.value = errorText(e)
  }
}

function paramsText(j: JobInfo) {
  return Object.entries(j.params)
    .filter(([, v]) => !(Array.isArray(v) && !v.length))
    .map(([, v]) => (Array.isArray(v) ? v.join(', ') : typeof v === 'number' && v > 1e5 ? fmtSteps(v) : String(v)))
    .join(' · ') || 'default settings'
}

const timeText = (j: JobInfo) => new Date(j.created * 1000).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })

onMounted(async () => {
  try {
    tasks.value = await api.tasks('analysis')
  } catch (e) {
    error.value = errorText(e)
  }
})

// another analysis (or the catalogue loaded for the first time) -> new form; ?go=1 starts it right away
watch(task, (t, old) => {
  if (!t || t.id === old?.id) return
  params.value = paramsFromQuery(t)
  job.value = null
  result.value = null
  error.value = ''
  if (route.query.go) {
    router.replace({ query: { ...route.query, go: undefined } })
    setTimeout(start, 0) // once the form has filled in the defaults
  }
})
</script>

<template>
  <section class="layout-aside">
    <aside class="card setup">
      <h2>Analyses</h2>
      <div class="task-list">
        <button v-for="t in tasks" :key="t.id" class="task-item" :class="{ sel: t.id === taskId }"
          @click="router.push({ name: 'analyses', params: { task: t.id } })">
          <div class="t">{{ t.title }}</div>
          <div class="d">{{ t.description }}</div>
        </button>
      </div>
      <template v-if="task">
        <h3 class="section" style="margin-top: 6px">Settings</h3>
        <ParamsForm :key="task.id" v-model="params" :schema="task.params_schema" />
        <button class="btn-primary" :disabled="busy" @click="start">Run analysis</button>
        <JobProgress :job="job" :error="error" />
        <template v-if="history.length">
          <h3 class="section" style="margin-top: 6px">Recent runs</h3>
          <div class="job-history">
            <button v-for="j in history" :key="j.id" class="job-row" :class="{ sel: j.id === job?.id }" @click="show(j)">
              <span class="p">{{ timeText(j) }} · {{ paramsText(j) }}</span>
              <span class="badge" :class="j.status" style="font-size: 11px">{{ j.status === 'done' ? `${j.seconds?.toFixed(1)} s` : j.status }}</span>
            </button>
          </div>
        </template>
      </template>
    </aside>

    <div>
      <ResultView v-if="result" :result="result" />
      <div v-else class="card empty">
        {{ busy ? 'Computing…' : task ? 'Set the parameters on the left and run the analysis.' : 'Loading the analysis catalogue…' }}
      </div>
    </div>
  </section>
</template>
