import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['src/**/*.test.ts'],
    setupFiles: ['src/__tests__/setup-webgpu.ts'],
    testTimeout: 60_000, // GPU init + 500 epochs on software renderer can be slow
    hookTimeout: 60_000,
  },
});
