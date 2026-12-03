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

/** Skryté skupiny (běhy) - stránka je poskytne přes provide(), bloky skryjí jejich řady a řádky. */
export const HIDDEN_GROUPS: InjectionKey<Ref<Set<string>>> = Symbol('hiddenGroups')
