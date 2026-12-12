import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    port: 5173,
    host: true,
    proxy: {
      '/api': {
        target: 'http://localhost:3456',
        changeOrigin: true,
      },
      '/analyze': {
        target: 'http://localhost:3456',
        changeOrigin: true,
      },
      '/health': {
        target: 'http://localhost:3456',
        changeOrigin: true,
      },
      '/models': {
        target: 'http://localhost:3456',
        changeOrigin: true,
      },
      '/output': {
        target: 'http://localhost:3456',
        changeOrigin: true,
      },
    },
  },
});
