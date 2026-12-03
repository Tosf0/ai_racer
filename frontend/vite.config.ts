import vue from '@vitejs/plugin-vue'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

// Vývoj: `npm run dev` (http://localhost:5173) - požadavky na /api jdou na backend (python -m backend).
// Produkce: `npm run build` -> dist/, který servíruje backend sám na http://localhost:8050.
const BACKEND = process.env.AI_RACER_BACKEND ?? 'http://127.0.0.1:8050'

export default defineConfig({
  plugins: [vue()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  server: { proxy: { '/api': { target: BACKEND, changeOrigin: true } } },
})
