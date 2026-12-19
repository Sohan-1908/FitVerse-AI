import basicSsl from '@vitejs/plugin-basic-ssl'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// `npm run dev`        -> http://localhost:5173 (camera works on localhost without HTTPS)
// `npm run dev:https`  -> https://<LAN-IP>:5173 with a self-signed cert, for phone testing
// /api is proxied to the FastAPI backend so the session cookie stays same-origin.
export default defineConfig(({ mode }) => ({
  plugins: [react(), ...(mode === 'https' ? [basicSsl()] : [])],
  server: {
    host: true,
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: false },
    },
  },
}))
