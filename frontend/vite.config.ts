import vue from '@vitejs/plugin-vue'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

// Development: `npm run dev` (http://localhost:5173) - requests to /api go to the backend (python -m backend).
// Production: `npm run build` -> dist/, served by the backend itself at http://localhost:8050.
const BACKEND = process.env.AI_RACER_BACKEND ?? 'http://127.0.0.1:8050'

export default defineConfig({
  plugins: [vue()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  server: { proxy: { '/api': { target: BACKEND, changeOrigin: true } } },
})
