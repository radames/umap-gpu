/**
 * Real-time API on the WebGPU path: bit-reproducibility of seeded GPU runs
 * (fit and step loops), per-device pipeline cache, GPU buffer release, and
 * forcing each backend. With backend 'gpu' the k-NN search runs on the GPU too.
 *
 * Skipped when WebGPU is unavailable (the `webgpu` package or a driver is
 * missing). navigator.gpu is installed in this worker only, in beforeAll.
 */
import { describe, it, expect, beforeAll, beforeEach } from 'vitest';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { UMAP } from '../umap';
import { getGPUDevice } from '../gpu/device';
import { AUTO_GPU_MIN_POINTS, resolveBackend } from '../layout-run';

const webGPUAvailable: boolean = (globalThis as Record<string, unknown>).__webGPUAvailable === true;

const here = dirname(fileURLToPath(import.meta.url));
const data: number[][] = JSON.parse(
  readFileSync(join(here, 'fixtures', 'umap-learn-parity.json'), 'utf8')
).data;
const n = data.length;

const arr = (a: Float32Array | null) => Array.from(a ?? []);

async function stepToEnd(umap: UMAP, chunk: number): Promise<void> {
  for (let guard = 0; !umap.isFinished && guard < 10_000; guard++) await umap.step(chunk);
}

describe.skipIf(!webGPUAvailable)('real-time API on WebGPU', () => {
  let device: GPUDevice;
  /** Every buffer created on the device, and whether it was destroyed. */
  const buffers: Array<{ buffer: GPUBuffer; destroyed: boolean }> = [];
  let pipelinesCreated = 0;

  const live = () => buffers.filter((b) => !b.destroyed).length;

  beforeAll(async () => {
    const { create } = await import('webgpu');
    const gpu = create([]);
    if (typeof globalThis.navigator === 'undefined') {
      Object.defineProperty(globalThis, 'navigator', {
        value: { gpu },
        configurable: true,
        writable: true,
      });
    } else {
      (globalThis.navigator as { gpu?: unknown }).gpu = gpu;
    }

    // Instrument the shared device before any fit compiles pipelines on it.
    device = (await getGPUDevice())!;
    const createBuffer = device.createBuffer.bind(device);
    device.createBuffer = (descriptor: GPUBufferDescriptor) => {
      const buffer = createBuffer(descriptor);
      const record = { buffer, destroyed: false };
      buffers.push(record);
      const destroy = buffer.destroy.bind(buffer);
      buffer.destroy = () => {
        record.destroyed = true;
        destroy();
      };
      return buffer;
    };
    const countPipeline = <F extends (...args: never[]) => unknown>(fn: F) =>
      ((...args: Parameters<F>) => {
        pipelinesCreated++;
        return fn(...args);
      }) as F;
    device.createComputePipeline = countPipeline(device.createComputePipeline.bind(device));
    device.createComputePipelineAsync = countPipeline(
      device.createComputePipelineAsync.bind(device)
    );
  });

  beforeEach(() => {
    buffers.length = 0;
  });

  it('compiles the k-NN and SGD pipelines once per device and reuses them across fits', async () => {
    const opts = { seed: 1, nNeighbors: 10, nEpochs: 20, backend: 'gpu' as const };
    await new UMAP(opts).fit(data);
    const afterFirst = pipelinesCreated;
    expect(afterFirst).toBe(3); // k-NN, SGD, apply-forces
    const second = new UMAP(opts);
    await second.fit(data);
    expect(second.activeBackend).toBe('gpu');
    expect(pipelinesCreated).toBe(afterFirst);
  });

  it('a seeded GPU fit is bit-reproducible, and a step loop equals it', async () => {
    const opts = { seed: 5, nNeighbors: 10, nEpochs: 150, backend: 'gpu' as const };
    const a = await new UMAP(opts).fit_transform(data);
    const b = await new UMAP(opts).fit_transform(data);
    expect(arr(b)).toEqual(arr(a));

    for (const chunk of [1, 7, 64]) {
      const umap = new UMAP(opts);
      await umap.initializeFit(data);
      expect(umap.activeBackend).toBe('gpu');
      await stepToEnd(umap, chunk);
      expect(arr(umap.embedding)).toEqual(arr(a));
    }
  });

  it('the k-NN stage keeps no GPU buffer', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 20, backend: 'gpu' });
    await umap.fit(data);
    expect(live()).toBe(0);
    await umap.transform(data.slice(0, 5));
    expect(live()).toBe(0);
  });

  it('releases every GPU buffer when a fit completes', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 30, backend: 'gpu' });
    await umap.fit(data);
    expect(buffers.length).toBeGreaterThan(0);
    expect(live()).toBe(0);
  });

  it('releases every GPU buffer when a step loop completes, including readback buffers', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 30, backend: 'gpu' });
    await umap.initializeFit(data);
    expect(live()).toBeGreaterThan(0);
    while (!umap.isFinished) {
      await umap.step(4);
      await umap.getEmbedding();
    }
    expect(live()).toBe(0);
  });

  it('aborting a GPU fit stops within one chunk, releases its buffers and keeps the model', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 30, backend: 'gpu' });
    await umap.fit(data);
    const before = umap.embedding;

    umap.setParams({ nEpochs: 500 });
    const controller = new AbortController();
    const seen: number[] = [];
    const run = umap.fit(data, {
      signal: controller.signal,
      onProgress: (epoch) => {
        seen.push(epoch);
        if (epoch >= 49) controller.abort();
      },
    });
    await expect(run).rejects.toMatchObject({ name: 'AbortError' });
    // Progress comes every 10 GPU epochs; nothing ran after the abort.
    expect(seen).toEqual([9, 19, 29, 39, 49]);
    expect(live()).toBe(0);
    expect(umap.embedding).toBe(before);
    expect(umap.totalEpochs).toBe(30);
  });

  it('a progress callback returning false stops a GPU fit and frees its buffers', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 300, backend: 'gpu' });
    await umap.fit(data, (epoch) => epoch < 29);
    expect(umap.epoch).toBe(30);
    expect(umap.isFinished).toBe(true);
    expect(umap.embedding).toHaveLength(n * 2);
    expect(live()).toBe(0);
  });

  it('releases the buffers of a run replaced by setParams() or ended by dispose()', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 100, backend: 'gpu' });
    await umap.initializeFit(data);
    await umap.step(10);
    const firstRun = buffers.length;
    umap.setParams({ minDist: 0.5 });
    await umap.step(10);
    expect(buffers.slice(0, firstRun).every((b) => b.destroyed)).toBe(true);
    expect(live()).toBeGreaterThan(0);

    umap.dispose();
    expect(live()).toBe(0);
    await expect(umap.step()).rejects.toThrow(/initializeFit\(\) or fit\(\)/);
  });

  it("backend 'cpu' never touches the GPU even when WebGPU is available", async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 20, backend: 'cpu' });
    await umap.fit(data);
    expect(umap.activeBackend).toBe('cpu');
    expect(buffers).toHaveLength(0);
  });

  it("backend 'auto' picks the GPU only from AUTO_GPU_MIN_POINTS points", async () => {
    expect(resolveBackend('auto', AUTO_GPU_MIN_POINTS - 1)).toBe('cpu');
    expect(resolveBackend('auto', AUTO_GPU_MIN_POINTS)).toBe('gpu');
    expect(resolveBackend('cpu', 1e6)).toBe('cpu');
    expect(resolveBackend('gpu', 10)).toBe('gpu');

    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 20 });
    await umap.fit(data);
    expect(umap.activeBackend).toBe(n >= AUTO_GPU_MIN_POINTS ? 'gpu' : 'cpu');
  });

  it('switching backend with setParams() re-runs the layout on the other path', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 20, backend: 'cpu' });
    await umap.fit(data);
    umap.setParams({ backend: 'gpu' });
    await stepToEnd(umap, 20);
    expect(umap.activeBackend).toBe('gpu');
    expect(live()).toBe(0);
  });
});
