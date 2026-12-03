<script setup lang="ts">
import { computed } from 'vue'
import { live } from '@/api/live'

const pills = computed(() => {
  const s = live.system
  if (!s) return []
  const out: { label: string; value: string; frac?: number }[] = [
    { label: 'CPU', value: `${s.cpu.toFixed(0)} %`, frac: s.cpu / 100 },
    { label: 'RAM (whole PC)', value: `${s.ram_used.toFixed(1)} / ${s.ram_total.toFixed(0)} GB`, frac: s.ram_used / s.ram_total },
  ]
  if (s.gpu) out.push({ label: 'GPU', value: `${s.gpu.util} %`, frac: s.gpu.util / 100 })
  out.push({
    label: 'Training',
    value: s.train_procs
      ? `${s.train_procs} processes · ${s.train_threads.toFixed(1)} threads · ${s.train_ram.toFixed(1)} GB RAM`
      : 'not running',
  })
  return out
})
</script>

<template>
  <div class="sys" aria-label="Computer usage">
    <div v-if="!live.connected" class="pill offline">Server <b>unavailable</b></div>
    <div v-for="p in pills" :key="p.label" class="pill">
      {{ p.label }} <b>{{ p.value }}</b>
      <span v-if="p.frac != null" class="meter"><i :style="{ width: `${Math.min(100, p.frac * 100).toFixed(0)}%` }"></i></span>
    </div>
  </div>
</template>
