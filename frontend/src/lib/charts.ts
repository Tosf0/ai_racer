import {
  Chart, Filler, Legend, LinearScale, LineController, LineElement, PointElement, Tooltip,
} from 'chart.js'
import type { InjectionKey, Ref } from 'vue'
import { INK } from './colors'

export function setupCharts() {
  Chart.register(LineController, LineElement, PointElement, LinearScale, Legend, Tooltip, Filler)
  Chart.defaults.color = INK.text2
  Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", sans-serif'
  Chart.defaults.font.size = 12
  Chart.defaults.borderColor = INK.grid
}

/** Hidden groups (runs) - the page provides them via provide(), blocks hide their series and rows. */
export const HIDDEN_GROUPS: InjectionKey<Ref<Set<string>>> = Symbol('hiddenGroups')
