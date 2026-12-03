<script setup lang="ts">
import { computed } from 'vue'
import type { BarListBlock } from '@/api/types'

const props = defineProps<{ block: BarListBlock }>()
const max = computed(() => Math.max(1, ...props.block.items.map((i) => i.value)))
</script>

<template>
  <div class="card block-card">
    <h3 class="section">{{ block.title }}</h3>
    <div v-if="!block.items.length" class="hint">{{ block.empty }}</div>
    <div v-for="it in block.items" :key="it.label" class="bar-row">
      <span>{{ it.label }}</span>
      <span class="cbar" :style="{ width: `${(it.value / max) * 100}%` }"></span>
      <span class="n">{{ it.value }}×</span>
    </div>
  </div>
</template>
