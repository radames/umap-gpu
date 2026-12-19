import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['benchmark/*.ts'],
    setupFiles: ['src/__tests__/setup-webgpu.ts'],
    testTimeout: 600_000,
    hookTimeout: 60_000,
    reporters: ['verbose'],
  },
});
