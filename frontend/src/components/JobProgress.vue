<script setup lang="ts">
import { api } from '@/api/client'
import type { JobInfo } from '@/api/types'

defineProps<{ job: JobInfo | null; error?: string }>()

const STATUS: Record<string, string> = {
  queued: 'Queued', running: 'Computing', done: 'Done', error: 'Error', cancelled: 'Cancelled',
}
</script>

<template>
  <div v-if="job || error" class="job-status">
    <div v-if="job" class="row">
      <span class="badge" :class="job.status">{{ STATUS[job.status] }}</span>
      <span v-if="job.status === 'running' || job.status === 'queued'" class="progress" style="height: 6px">
        <i :style="{ width: `${(job.progress * 100).toFixed(0)}%` }"></i>
      </span>
      <span v-if="job.status === 'done' && job.seconds != null" class="muted">in {{ job.seconds.toFixed(1) }} s</span>
      <button v-if="job.status === 'running' || job.status === 'queued'" class="btn" @click="api.cancel(job.id)">Cancel</button>
    </div>
    <div v-if="job?.message && job.status === 'running'" class="hint">{{ job.message }}</div>
    <p v-if="error" class="msg err">{{ error }}</p>
  </div>
</template>
