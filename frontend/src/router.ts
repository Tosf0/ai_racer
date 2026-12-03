/**
 * Pages. Links can be shared / bookmarked:
 *   /race?track=Monza&go=1                             starts a race at Monza right away
 *   /analyses/evolution?run=ppo_tabule&track=Spa&go=1   starts an analysis with parameters right away
 */
import { createRouter, createWebHistory } from 'vue-router'
import AnalysesView from './views/AnalysesView.vue'
import RaceView from './views/RaceView.vue'
import TrainingView from './views/TrainingView.vue'

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', name: 'training', component: TrainingView, meta: { title: 'Training' } },
    { path: '/analyses/:task?', name: 'analyses', component: AnalysesView, meta: { title: 'Analyses' } },
    { path: '/race', name: 'race', component: RaceView, meta: { title: 'Race' } },
    // old links (#race/Monza, #evolution/run/track) are redirected by App.vue
    { path: '/:rest(.*)*', redirect: '/' },
  ],
})

router.afterEach((to) => {
  document.title = `${to.meta.title ?? ''} · AI Racer`
})
