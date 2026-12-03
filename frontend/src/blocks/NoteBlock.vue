<script setup lang="ts">
import type { NoteBlock } from '@/api/types'

defineProps<{ block: NoteBlock }>()
</script>

<template>
  <div class="note" :class="block.tone">{{ block.text }}</div>
</template>
