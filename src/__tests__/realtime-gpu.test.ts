/**
 * Real-time API on the WebGPU path: bit-reproducibility of seeded GPU runs
 * (fit and step loops), per-device pipeline cache, GPU buffer release, and
 * forcing each backend. With backend 'gpu' the k-NN search runs on the GPU too.
 *
 * Skipped when WebGPU is unavailable (the `webgpu` package or a driver is
 * missing). navigator.gpu is installed in this worker only, in beforeAll.
 */
import { describe, it, expect, beforeAll, beforeEach, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { UMAP } from '../umap';
import { getGPUDevice, getSgdPipelines } from '../gpu/device';
import { GPUSgd, GPUSgdRun, isSymmetricGraph } from '../gpu/sgd';
import { makeRng } from '../rng';
import { computeFuzzySimplicialSet } from '../fuzzy-set';
import { computeEpochsPerSample, pruneGraph } from '../umap';
import { exactKnn } from './test-helpers';
import { AUTO_GPU_MIN_POINTS, LayoutRun, resolveBackend } from '../layout-run';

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

  it.each([2, 3])('batches epochs and covers a 2D grid for %i components', async (dim) => {
    const pipelines = await getSgdPipelines(device, dim);
    // Constrain both dispatches to two workgroups per axis. This exercises
    // the same path as >16M edges without a huge allocation in CI.
    const submit = vi.fn(device.queue.submit.bind(device.queue));
    const limited = {
      limits: {
        maxBufferSize: 4096,
        maxStorageBufferBindingSize: 4096,
        maxComputeWorkgroupsPerDimension: 2,
        minUniformBufferOffsetAlignment: device.limits.minUniformBufferOffsetAlignment,
      },
      createBuffer: device.createBuffer.bind(device),
      createBindGroup: device.createBindGroup.bind(device),
      createCommandEncoder: device.createCommandEncoder.bind(device),
      queue: { submit, writeBuffer: device.queue.writeBuffer.bind(device.queue) },
    } as unknown as GPUDevice;
    const vertices = 300;
    const head = Uint32Array.from({ length: 900 }, (_, i) => i % vertices);
    const tail = Uint32Array.from(head, (i) => (i + 1) % vertices);
    const initial = Float32Array.from({ length: vertices * dim }, (_, i) => Math.sin(i));
    async function optimize(gpu: GPUDevice, chunk: number) {
      const run = new GPUSgdRun(
        gpu,
        pipelines,
        initial,
        head,
        tail,
        new Float32Array(head.length).fill(1),
        vertices,
        dim,
        23,
        { a: 1, b: 1, gamma: 1, negativeSampleRate: 5 },
        makeRng(7)
      );
      try {
        while (run.epoch < run.nEpochs) await run.runEpochs(chunk);
        return await run.read();
      } finally {
        run.end();
      }
    }
    const actual = await optimize(limited, 23);
    expect(submit).toHaveBeenCalledTimes(4); // 10 + 10 + 3 epochs, then readback
    expect(actual).toEqual(await optimize(device, 1));
    expect(actual.at(-1)).not.toBe(initial.at(-1));
    expect(live()).toBe(0);
    const tiny = { ...limited, limits: { ...limited.limits, maxBufferSize: 1024 } };
    await expect(optimize(tiny, 1)).rejects.toThrow(/storage buffer limit/);
    expect(live()).toBe(0);
  });

  // 1-3: usual sizes; 64 and 65: either side of the shader's LOCAL_DIMS.
  it.each([1, 2, 3, 5, 64, 65])(
    'gives a symmetric graph the same result with and without the tail scatter (%i components)',
    async (dim) => {
      const knn = exactKnn(data, 10);
      const graph = pruneGraph(computeFuzzySimplicialSet(knn.indices, knn.distances, 10), 60);
      const eps = computeEpochsPerSample(graph.vals, 60);
      const initial = Float32Array.from({ length: n * dim }, (_, i) => 5 + 5 * Math.sin(i * i));
      const sgd = new GPUSgd();
      await sgd.init();
      // No repulsion: its samples depend on the edge order through the seeds.
      const params = { a: 1.5, b: 0.9, gamma: 0, negativeSampleRate: 0 };
      const optimize = (rows: Uint32Array, cols: Uint32Array, periods: ArrayLike<number>) =>
        sgd.optimize(initial, rows, cols, periods, n, dim, 60, params);

      const bits = (periods: ArrayLike<number>) =>
        new Uint32Array(Float32Array.from(periods).buffer);
      expect(isSymmetricGraph(graph.rows, graph.cols, bits(eps))).toBe(true);
      const direct = await optimize(graph.rows, graph.cols, eps);
      // An extra edge that never fires makes the graph asymmetric: it scatters.
      const rows = Uint32Array.from([...graph.rows, 0]);
      const cols = Uint32Array.from([...graph.cols, 1]);
      const periods = [...eps, -1];
      expect(isSymmetricGraph(rows, cols, bits(periods))).toBe(false);
      expect(arr(await optimize(rows, cols, periods))).toEqual(arr(direct));
      expect(arr(direct)).not.toEqual(arr(initial));
    }
  );

  it('moves both endpoints of a directed edge by opposite amounts', async () => {
    const sgd = new GPUSgd();
    await sgd.init();
    for (const dim of [2, 3]) {
      const initial = new Float32Array(2 * dim).fill(-1, 0, dim).fill(1, dim);
      const result = await sgd.optimize(
        initial,
        new Uint32Array([0]),
        new Uint32Array([1]),
        [1],
        2,
        dim,
        2,
        { a: 1, b: 1, gamma: 0, negativeSampleRate: 0 }
      );
      for (let d = 0; d < dim; d++) {
        expect(result[d]).toBeGreaterThan(-1);
        expect(result[dim + d]).toBe(-result[d]);
      }
    }
  });

  it('recovers from a failed GPU readback under auto and releases resources', async () => {
    const count = AUTO_GPU_MIN_POINTS;
    const run = await LayoutRun.start({
      graph: {
        nVertices: count,
        rows: new Uint32Array([0, 1]),
        cols: new Uint32Array([1, 0]),
        vals: new Float32Array([1, 1]),
      },
      epochsPerSample: new Float64Array([1, 1]),
      initial: Float32Array.from({ length: count * 2 }, (_, i) => i),
      nVertices: count,
      nComponents: 2,
      nEpochs: 3,
      params: { a: 1, b: 1, gamma: 1, negativeSampleRate: 0 },
      rng: makeRng(7),
      backend: 'auto',
    });
    const read = vi.spyOn(GPUSgdRun.prototype, 'read').mockRejectedValueOnce(new Error('GPU lost'));
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      expect(run.backend).toBe('gpu');
      await run.runEpochs(2);
      const result = await run.read();
      expect(result[0]).toBeGreaterThan(0);
      expect(run.backend).toBe('cpu');
      expect(run.epoch).toBe(2);
      expect(live()).toBe(0);
      await run.runEpochs(1);
    } finally {
      read.mockRestore();
      warn.mockRestore();
      run.end();
    }
    expect(run.epoch).toBe(3);
    expect(run.live).toBe(false);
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
