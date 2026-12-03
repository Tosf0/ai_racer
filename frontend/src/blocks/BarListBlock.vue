<script setup lang="ts">
import { computed } from 'vue'
import type { BarListBlock } from '@/api/types'
import { formatValue } from '@/lib/format'

const props = defineProps<{ block: BarListBlock }>()
const fmt = computed(() => props.block.format ?? 'count')
const max = computed(() => Math.max(fmt.value === 'count' ? 1 : 1e-9, ...props.block.items.map((i) => i.value)))
const show = (v: number) => (fmt.value === 'count' ? `${v}×` : formatValue(v, fmt.value))
</script>

<template>
  <div class="card block-card">
    <h3 class="section">{{ block.title }}</h3>
    <div v-if="!block.items.length" class="hint">{{ block.empty }}</div>
    <div v-for="it in block.items" :key="it.label" class="bar-row">
      <span>{{ it.label }}</span>
      <span class="cbar" :style="{ width: `${(it.value / max) * 100}%` }"></span>
      <span class="n">{{ show(it.value) }}</span>
    </div>
  </div>
</template>
