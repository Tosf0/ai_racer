<script setup lang="ts">
import type { TaskResult } from '@/api/types'
import { BLOCKS } from './registry'

withDefaults(defineProps<{ result: TaskResult; showHeader?: boolean }>(), { showHeader: true })
</script>

<template>
  <div>
    <div v-if="showHeader" class="result-head">
      <div class="title">{{ result.title }}</div>
      <div v-if="result.subtitle" class="sub">{{ result.subtitle }}</div>
    </div>
    <div class="blocks">
      <template v-for="(b, i) in result.blocks" :key="i">
        <div :class="{ 'block-wide': BLOCKS[b.type]?.wide ?? true }">
          <component :is="BLOCKS[b.type].component" v-if="BLOCKS[b.type]" :block="b" />
          <div v-else class="note warning">Unknown block type “{{ b.type }}” – is the frontend older than the backend?</div>
        </div>
      </template>
    </div>
  </div>
</template>
