/**
 * Stránky. Odkazy se dají sdílet / uložit:
 *   /race?track=Monza&go=1                             rovnou spustí závod na Monze
 *   /analyses/evolution?run=ppo_tabule&track=Spa&go=1   rovnou spustí analýzu s parametry
 */
import { createRouter, createWebHistory } from 'vue-router'
import AnalysesView from './views/AnalysesView.vue'
import RaceView from './views/RaceView.vue'
import TrainingView from './views/TrainingView.vue'

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', name: 'training', component: TrainingView, meta: { title: 'Trénink' } },
    { path: '/analyses/:task?', name: 'analyses', component: AnalysesView, meta: { title: 'Analýzy' } },
    { path: '/race', name: 'race', component: RaceView, meta: { title: 'Závod' } },
    // staré odkazy (#race/Monza, #evolution/běh/trať) přesměruje App.vue
    { path: '/:rest(.*)*', redirect: '/' },
  ],
})

router.afterEach((to) => {
  document.title = `${to.meta.title ?? ''} · AI Racer`
})
