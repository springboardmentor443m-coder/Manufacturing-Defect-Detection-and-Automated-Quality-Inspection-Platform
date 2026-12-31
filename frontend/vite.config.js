import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Forward /api requests to the FastAPI backend during dev/preview. The browser only
// talks to its own origin (localhost, 127.0.0.1 or a LAN IP), so there are no CORS or
// wrong-host API failures regardless of which address the app is opened on.
const apiProxy = {
  '/api': {
    target: process.env.VITE_BACKEND_URL || 'http://127.0.0.1:8000',
    changeOrigin: true,
  },
};

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: apiProxy },
  preview: { proxy: apiProxy },
});
