<script setup lang="ts">
import { onMounted } from 'vue'
import { useRouter } from 'vue-router'
import SystemBar from './components/SystemBar.vue'

const router = useRouter()

// old links from the previous dashboard: #race/Monza, #evolution/<run>/<track>
onMounted(() => {
  const [view, a, b] = location.hash.replace(/^#/, '').split('/').map(decodeURIComponent)
  if (view === 'race' && a) router.replace({ name: 'race', query: { track: a, go: '1' } })
  else if (view === 'evolution' && a)
    router.replace({ name: 'analyses', params: { task: 'evolution' }, query: { run: a, ...(b ? { track: b } : {}), go: '1' } })
})
</script>

<template>
  <header class="topbar">
    <div class="brand"><span class="brand-mark" aria-hidden="true"></span>AI RACER</div>
    <nav class="tabs">
      <RouterLink class="tab" :to="{ name: 'training' }" exact-active-class="active">Training</RouterLink>
      <RouterLink class="tab" :to="{ name: 'analyses' }" active-class="active">Analyses</RouterLink>
      <RouterLink class="tab" :to="{ name: 'race' }" active-class="active">Race</RouterLink>
    </nav>
    <SystemBar />
  </header>
  <main>
    <RouterView v-slot="{ Component }">
      <KeepAlive>
        <component :is="Component" />
      </KeepAlive>
    </RouterView>
  </main>
</template>
