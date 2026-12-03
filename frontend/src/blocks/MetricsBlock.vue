<script setup lang="ts">
import type { MetricsBlock } from '@/api/types'
import { formatValue } from '@/lib/format'

defineProps<{ block: MetricsBlock }>()
</script>

<template>
  <div class="card block-card">
    <h3 v-if="block.title" style="margin-bottom: 10px">{{ block.title }}</h3>
    <div class="metrics-grid">
      <div v-for="m in block.items" :key="m.label" class="stat">
        <div class="k">{{ m.label }}</div>
        <div class="v">{{ formatValue(m.value, m.format) }} <span v-if="m.note" class="note-inline muted" style="font-size: 12px">{{ m.note }}</span></div>
      </div>
    </div>
  </div>
</template>
