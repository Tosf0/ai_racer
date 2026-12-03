<script setup lang="ts">
/**
 * Task parameter form generated from JSON Schema (the Pydantic model on the backend).
 * Supports: text, number (min/max), yes/no, fixed choice (x-options) and choice from data (x-source:
 * runs, tracks, race_entrants) - single and as a list (array).
 */
import { computed, onMounted, ref, watch } from 'vue'
import { api } from '@/api/client'
import { live } from '@/api/live'
import type { Entrant, ParamSchema, ParamsSchema } from '@/api/types'
import { colorFor } from '@/lib/colors'
import TrackSelect from './TrackSelect.vue'

const props = defineProps<{ schema: ParamsSchema }>()
const model = defineModel<Record<string, any>>({ required: true })
const entrants = ref<Entrant[]>([])

const fields = computed(() => Object.entries(props.schema.properties).map(([key, s]) => ({ key, s, kind: kindOf(s) })))
const runNames = computed(() => live.runs.map((r) => r.name))

type Kind = 'track' | 'run' | 'runs' | 'entrants' | 'options' | 'number' | 'bool' | 'text'
function kindOf(s: ParamSchema): Kind {
  const src = s['x-source']
  if (s.type === 'array') return src === 'race_entrants' ? 'entrants' : 'runs'
  if (src === 'tracks') return 'track'
  if (src === 'runs') return 'run'
  if (s['x-options']) return 'options'
  if (s.type === 'integer' || s.type === 'number') return 'number'
  if (s.type === 'boolean') return 'bool'
  return 'text'
}

/** Defaults from the schema (only for fields that don't have a value yet). */
function fillDefaults() {
  for (const { key, s, kind } of fields.value) {
    if (model.value[key] !== undefined) continue
    if (s.default !== undefined) model.value[key] = JSON.parse(JSON.stringify(s.default)) // the schema is a reactive proxy - structuredClone can't clone it
    else if (kind === 'runs' || kind === 'entrants') model.value[key] = []
    else if (kind === 'run' && runNames.value.length) model.value[key] = runNames.value[runNames.value.length - 1]
  }
}

function toggle(key: string, v: string) {
  const arr: string[] = model.value[key] ?? []
  model.value[key] = arr.includes(v) ? arr.filter((x) => x !== v) : [...arr, v]
}

onMounted(async () => {
  fillDefaults()
  if (fields.value.some((f) => f.kind === 'entrants')) entrants.value = await api.entrants()
})
watch(() => props.schema, fillDefaults)
watch(runNames, fillDefaults)
</script>

<template>
  <div class="setup">
    <div v-for="{ key, s, kind } in fields" :key="key" class="field">
      <span>{{ s.title ?? key }}</span>
      <TrackSelect v-if="kind === 'track'" v-model="model[key]" />
      <select v-else-if="kind === 'run'" v-model="model[key]">
        <option v-for="r in runNames" :key="r" :value="r">{{ r }}</option>
      </select>
      <select v-else-if="kind === 'options'" v-model="model[key]">
        <option v-for="o in s['x-options']" :key="String(o.value)" :value="o.value">{{ o.label }}</option>
      </select>
      <input v-else-if="kind === 'number'" v-model.number="model[key]" type="number"
        :min="s.minimum" :max="s.maximum" :step="s.type === 'integer' ? 1 : 'any'">
      <input v-else-if="kind === 'bool'" v-model="model[key]" type="checkbox">
      <div v-else-if="kind === 'runs'" class="checklist">
        <label v-for="r in runNames" :key="r" class="check">
          <input type="checkbox" :checked="model[key]?.includes(r)" @change="toggle(key, r)">
          <span class="sw" :style="{ background: colorFor(r) }"></span>{{ r }}
        </label>
      </div>
      <div v-else-if="kind === 'entrants'" class="checklist">
        <label v-for="e in entrants" :key="e.id" class="check">
          <input type="checkbox" :checked="model[key]?.includes(e.id)" @change="toggle(key, e.id)">
          <span class="sw" :style="{ background: colorFor(e.color_key) }"></span>{{ e.label }}<small>{{ e.note }}</small>
        </label>
      </div>
      <input v-else v-model="model[key]" type="text">
      <span v-if="s.description" class="desc">{{ s.description }}</span>
    </div>
  </div>
</template>
