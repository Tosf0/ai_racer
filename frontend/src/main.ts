import { createApp } from 'vue'
import App from './App.vue'
import { startLive } from './api/live'
import { setupCharts } from './lib/charts'
import { router } from './router'
import './styles.css'

setupCharts()
startLive()
createApp(App).use(router).mount('#app')
