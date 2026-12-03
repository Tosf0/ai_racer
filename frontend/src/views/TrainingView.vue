<script setup lang="ts">
/**
 * Trénink: živé karty běhů (z /api/live) + grafy a tabulky z analýzy "runs_recap".
 * Analýza se přepočítá pokaždé, když se změní některý běh nebo dorazí referenční časy autopilotů.
 */
import { provide, ref, shallowRef, watch } from 'vue'
import { errorText, runJob } from '@/api/client'
import { live } from '@/api/live'
import type { TaskResult } from '@/api/types'
import ResultView from '@/blocks/ResultView.vue'
import RunCard from '@/components/RunCard.vue'
import { HIDDEN_GROUPS } from '@/lib/charts'
import { colorFor } from '@/lib/colors'
import { loadTrackList } from '@/lib/tracks'

const STORE_KEY = 'hiddenRuns'
const hidden = ref(new Set<string>(JSON.parse(localStorage.getItem(STORE_KEY) || '[]')))
provide(HIDDEN_GROUPS, hidden)

function toggle(name: string) {
  const s = new Set(hidden.value)
  if (s.has(name)) s.delete(name)
  else s.add(name)
  hidden.value = s
  localStorage.setItem(STORE_KEY, JSON.stringify([...s]))
}

const recap = shallowRef<TaskResult | null>(null)
const error = ref('')
let busy = false
let again = false

async function refreshRecap() {
  if (busy) { again = true; return } // přepočet už běží -> po něm ještě jednou
  busy = true
  try {
    await loadTrackList() // názvy tratí v nadpisech
    const [, res] = await runJob('runs_recap', {})
    recap.value = res
    error.value = ''
  } catch (e) {
    error.value = errorText(e)
  } finally {
    busy = false
    if (again) { again = false; refreshRecap() }
  }
}

watch(() => [live.runsVersion, live.references.ready], () => { if (live.runsLoaded) refreshRecap() }, { immediate: true })
</script>

<template>
  <section>
    <div class="filter-row">
      <span class="label">Běhy</span>
      <div class="chips">
        <button v-for="r in live.runs" :key="r.name" class="chip" :class="{ off: hidden.has(r.name) }" @click="toggle(r.name)">
          <span class="sw" :style="{ background: colorFor(r.name) }"></span>{{ r.name }}
        </button>
      </div>
      <span class="hint">klikni = skrýt / zobrazit v grafech a tabulkách</span>
    </div>

    <div class="cards">
      <div v-if="!live.runsLoaded" class="empty card">{{ live.connected ? 'Načítám běhy…' : 'Připojuji se k serveru…' }}</div>
      <div v-else-if="!live.runs.length" class="empty card">Zatím žádný trénink. Spusť <code>train.py</code>.</div>
      <RunCard v-for="r in live.runs" :key="r.name" :run="r" />
    </div>

    <p v-if="error" class="msg err">{{ error }}</p>
    <ResultView v-if="recap" :result="recap" :show-header="false" />
  </section>
</template>
