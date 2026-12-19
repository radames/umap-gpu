import { defineConfig } from 'vite';
import { resolve } from 'node:path';

const demoRoot = resolve(__dirname, 'examples/realtime');

export default defineConfig(({ command, mode }) => {
  if (mode === 'demo') {
    // `npm run demo:build`: the real-time demo as a static site, emitted under
    // the VitePress output so one Pages artifact serves docs and demo. Served at
    // <pages root>/demo/, so `base` must match (override with DEMO_BASE).
    return {
      root: demoRoot,
      base: process.env.DEMO_BASE ?? '/umap-gpu/demo/',
      // hnswlib-wasm inlines its .wasm into its JS chunk, so there is no
      // separate asset URL to resolve under `base`. It uses top-level await.
      build: {
        outDir: resolve(__dirname, 'docs/.vitepress/dist/demo'),
        emptyOutDir: true,
        target: 'esnext',
      },
    };
  }
  return command === 'serve'
    ? {
        // `npm run dev`: the real-time demo in examples/realtime, importing the
        // library from src/. Not part of the build or the npm package.
        root: demoRoot,
        server: { fs: { allow: [__dirname] } },
      }
    : {
        build: {
          lib: {
            entry: resolve(__dirname, 'src/index.ts'),
            formats: ['es'],
            fileName: 'index',
          },
          rollupOptions: {
            external: ['hnswlib-wasm'],
          },
        },
      };
});
