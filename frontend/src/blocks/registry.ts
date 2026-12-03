/**
 * Typ bloku -> komponenta. Nový typ bloku: komponenta tady + funkce v backend/blocks.py + typ v api/types.ts.
 * Analýzy skládané z existujících bloků nepotřebují ve frontendu žádnou změnu.
 */
import type { Component } from 'vue'
import BarListBlock from './BarListBlock.vue'
import LapReplayBlock from './LapReplayBlock.vue'
import LineChartBlock from './LineChartBlock.vue'
import MetricsBlock from './MetricsBlock.vue'
import NoteBlock from './NoteBlock.vue'
import RaceReplayBlock from './RaceReplayBlock.vue'
import TableBlock from './TableBlock.vue'

export const BLOCKS: Record<string, { component: Component; wide: boolean }> = {
  metrics: { component: MetricsBlock, wide: true },
  table: { component: TableBlock, wide: true },
  line_chart: { component: LineChartBlock, wide: false },
  bar_list: { component: BarListBlock, wide: false },
  note: { component: NoteBlock, wide: true },
  lap_replay: { component: LapReplayBlock, wide: true },
  race_replay: { component: RaceReplayBlock, wide: true },
}
