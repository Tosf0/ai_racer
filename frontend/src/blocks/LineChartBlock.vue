<script setup lang="ts">
import { Chart, type ChartDataset } from 'chart.js'
import { inject, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import type { Axis, LineChartBlock } from '@/api/types'
import { HIDDEN_GROUPS } from '@/lib/charts'
import { colorFor, INK } from '@/lib/colors'
import { formatValue } from '@/lib/format'

const props = defineProps<{ block: LineChartBlock }>()
const hidden = inject(HIDDEN_GROUPS, ref(new Set<string>()))
const canvas = ref<HTMLCanvasElement>()
const chart = shallowRef<Chart<'line'>>()
// Series switched off by a click in the legend, by label. Chart.js keeps this state on its own dataset objects,
// which are replaced on every data refresh (live training) - without this set they would all turn back on.
const legendOff = new Set<string>()

/** Axis labels: lap times without thousandths, percentages as whole %. */
const tick = (a: Axis) => (v: number | string) => {
  const n = Number(v)
  if (a.format === 'lap') return formatValue(n, 'lap').replace(/\.\d+$/, '')
  if (a.format === 'pct') return `${Math.round(n * 100)} %`
  return formatValue(n, a.format)
}

const scale = (a: Axis, extra = {}) => ({
  type: 'linear' as const,
  min: a.min ?? undefined,
  max: a.max ?? undefined,
  grace: '5%',
  grid: { color: INK.grid },
  border: { color: INK.axis },
  ticks: { callback: tick(a), maxTicksLimit: 8 },
  title: { display: true, text: a.label },
  ...extra,
})

function datasets(): ChartDataset<'line', { x: number; y: number | null }[]>[] {
  return props.block.series
    .filter((s) => !s.group || !hidden.value.has(s.group))
    .map((s) => {
      const c = colorFor(s.color_key)
      return {
        label: s.label,
        data: s.points.map(([x, y]) => ({ x, y })),
        borderColor: c,
        backgroundColor: c,
        spanGaps: false,
        borderDash: s.dashed ? [6, 4] : undefined,
        borderWidth: s.dashed ? 1.5 : 2,
        hidden: legendOff.has(s.label),
      }
    })
}

onMounted(() => {
  const { x, y } = props.block
  chart.value = new Chart(canvas.value!, {
    type: 'line',
    data: { datasets: datasets() as any },
    options: {
      animation: false, responsive: true, maintainAspectRatio: false, parsing: false, normalized: true,
      interaction: { mode: 'nearest', axis: 'x', intersect: false },
      scales: { x: scale(x, { grace: 0 }), y: scale(y) },
      elements: { line: { borderWidth: 2, tension: 0.15 }, point: { radius: 0, hoverRadius: 5, hitRadius: 12 } },
      plugins: {
        legend: {
          position: 'bottom',
          labels: { usePointStyle: true, pointStyle: 'line', boxWidth: 24, padding: 14 },
          onClick: (_e, item, legend) => {
            const ds = legend.chart.data.datasets[item.datasetIndex!]
            if (legendOff.has(item.text)) legendOff.delete(item.text)
            else legendOff.add(item.text)
            ds.hidden = legendOff.has(item.text)
            legend.chart.getDatasetMeta(item.datasetIndex!).hidden = null as any  // let dataset.hidden decide
            legend.chart.update('none')
          },
        },
        tooltip: {
          backgroundColor: '#222', borderColor: 'rgba(255,255,255,.12)', borderWidth: 1, padding: 10,
          titleColor: INK.text, bodyColor: INK.text,
          callbacks: {
            title: (items) => (items.length ? `${formatValue(items[0].parsed.x, x.format)} · ${x.label}` : ''),
            label: (it) => ` ${it.dataset.label}: ${formatValue(it.parsed.y, y.format)}`,
          },
        },
      },
    },
  })
})

watch([() => props.block, () => hidden.value], () => {
  if (!chart.value) return
  const { x, y } = props.block
  chart.value.data.datasets = datasets() as any
  chart.value.options.scales = { x: scale(x, { grace: 0 }), y: scale(y) }
  chart.value.update('none')
}, { deep: false })

onBeforeUnmount(() => chart.value?.destroy())
</script>

<template>
  <div class="card chart-card">
    <h3>{{ block.title }}</h3>
    <div class="sub">{{ block.subtitle }}</div>
    <div class="chart-box"><canvas ref="canvas"></canvas></div>
  </div>
</template>
