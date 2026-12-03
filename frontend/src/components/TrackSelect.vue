<script setup lang="ts">
import { onMounted } from 'vue'
import { loadTrackList, trackGroups, trackLabel, trackStore } from '@/lib/tracks'

const model = defineModel<string>({ required: true })
onMounted(async () => {
  const ids = await loadTrackList()
  if (!ids.includes(model.value)) model.value = ids.includes('Spa') ? 'Spa' : ids[0]
})
</script>

<template>
  <select v-model="model">
    <optgroup v-for="g in trackGroups(trackStore.ids)" :key="g.label" :label="g.label">
      <option v-for="t in g.ids" :key="t" :value="t">{{ trackLabel(t) }}</option>
    </optgroup>
  </select>
</template>
