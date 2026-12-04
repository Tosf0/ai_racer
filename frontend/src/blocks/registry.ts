/**
 * Block type -> component. New block type: a component here + a function in backend/blocks.py + a type in api/types.ts.
 * Analyses built from existing blocks need no change in the frontend.
 */
import type { Component } from 'vue'
import BarListBlock from './BarListBlock.vue'
import LapReplayBlock from './LapReplayBlock.vue'
import LineChartBlock from './LineChartBlock.vue'
import MetricsBlock from './MetricsBlock.vue'
import NoteBlock from './NoteBlock.vue'
import RaceReplayBlock from './RaceReplayBlock.vue'
import TableBlock from './TableBlock.vue'
import TrackMapBlock from './TrackMapBlock.vue'

export const BLOCKS: Record<string, { component: Component; wide: boolean }> = {
  metrics: { component: MetricsBlock, wide: true },
  table: { component: TableBlock, wide: true },
  line_chart: { component: LineChartBlock, wide: false },
  bar_list: { component: BarListBlock, wide: false },
  note: { component: NoteBlock, wide: true },
  lap_replay: { component: LapReplayBlock, wide: true },
  race_replay: { component: RaceReplayBlock, wide: true },
  track_map: { component: TrackMapBlock, wide: true },
}
