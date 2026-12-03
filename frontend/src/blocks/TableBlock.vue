<script setup lang="ts">
import { computed, inject, ref } from 'vue'
import type { Cell, TableBlock, ValueFormat } from '@/api/types'
import { HIDDEN_GROUPS } from '@/lib/charts'
import { colorFor } from '@/lib/colors'
import { formatValue } from '@/lib/format'

const props = defineProps<{ block: TableBlock }>()
const hidden = inject(HIDDEN_GROUPS, ref(new Set<string>()))
const rows = computed(() => props.block.rows.filter((r) => !r.group || !hidden.value.has(r.group)))

interface ShownCell { text: string; cls: (string | false)[]; suffix: string | null }

function cell(v: Cell | undefined, format: ValueFormat): ShownCell {
  if (v != null && typeof v === 'object') {
    const text = v.text ?? formatValue(v.value, format)
    return { text, cls: [!!v.muted && 'muted', !!v.strike && 'strike', !!v.tone && `tone tone-${v.tone}`], suffix: v.suffix ?? null }
  }
  return { text: formatValue(v, format), cls: [v == null && 'muted'], suffix: null }
}
</script>

<template>
  <component :is="block.collapsed ? 'details' : 'div'" class="card block-card">
    <component :is="block.collapsed ? 'summary' : 'h3'">{{ block.title }}</component>
    <div class="table-wrap">
      <table v-if="rows.length">
        <thead>
          <tr><th v-for="c in block.columns" :key="c.key">{{ c.label }}</th></tr>
        </thead>
        <tbody>
          <tr v-for="(r, i) in rows" :key="i">
            <td v-for="(c, k) in block.columns" :key="c.key">
              <span v-if="k === 0 && r.color_key" class="sw" :style="{ background: colorFor(r.color_key), marginRight: '6px', width: '8px', height: '8px' }"></span>
              <template v-for="x in [cell(r[c.key], c.format)]" :key="0">
                <span :class="x.cls">{{ x.text }}</span>
                <span v-if="x.suffix" class="suffix">{{ x.suffix }}</span>
              </template>
            </td>
          </tr>
        </tbody>
      </table>
      <div v-else class="empty">{{ block.empty }}</div>
    </div>
  </component>
</template>
