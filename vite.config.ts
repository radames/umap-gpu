import { defineConfig } from 'vite';
import { resolve } from 'node:path';

export default defineConfig(({ command }) =>
  command === 'serve'
    ? {
        // `npm run dev`: the real-time demo in examples/realtime, importing the
        // library from src/. Not part of the build or the npm package.
        root: resolve(__dirname, 'examples/realtime'),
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
      }
);
