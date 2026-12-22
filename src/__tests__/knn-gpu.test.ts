/**
 * Exact k-NN on WebGPU (`gpu/knn.ts`, `shaders/knn.wgsl`) against the CPU
 * search, and `computeKnn`'s backend selection and fallback with a GPU.
 *
 * Skipped when WebGPU is unavailable (the `webgpu` package or a driver is
 * missing). navigator.gpu is installed in this worker only, in beforeAll.
 */
import { describe, it, expect, vi, beforeAll, afterEach } from 'vitest';

vi.mock('../gpu/knn', async (importOriginal) => {
  const mod = await importOriginal<typeof import('../gpu/knn')>();
  return { ...mod, gpuKnn: vi.fn(mod.gpuKnn) };
});

import { gpuKnn, packRows } from '../gpu/knn';
import { runGpuBatches, type CreateBuffer } from '../gpu/batches';
import { cpuKnn } from '../fallback/cpu-knn';
import {
  computeKnn,
  AUTO_GPU_KNN_MIN_QUERIES,
  AUTO_GPU_KNN_MIN_WORK,
  knnWork,
  resolveKnnBackend,
} from '../knn';
import { getGPUDevice, getKnnPipeline } from '../gpu/device';
import { METRICS, metricDistance, type UMAPMetric } from '../metric';
import { makeRng } from '../rng';
import { clusteredIntegers, randomMatrix } from './test-helpers';

const webGPUAvailable: boolean = (globalThis as Record<string, unknown>).__webGPUAvailable === true;
const gpuKnnSpy = vi.mocked(gpuKnn);

/**
 * Small integers: every squared distance is an exact integer in float32 and
 * float64, so both backends must agree bit for bit, ties included (there are
 * many).
 */
function integerMatrix(n: number, dim: number, seed: number): Float32Array {
  const rng = makeRng(seed);
  const out = new Float32Array(n * dim);
  for (let i = 0; i < out.length; i++) out[i] = Math.floor(rng() * 4);
  return out;
}

describe('scoped GPU submissions', () => {
  it('closes scopes before yielding and after a synchronous failure', async () => {
    const pushErrorScope = vi.fn();
    const popErrorScope = vi.fn(async () => null);
    const destroy = vi.fn();
    const device = {
      pushErrorScope,
      popErrorScope,
      createBuffer: () => ({ destroy }),
    } as unknown as GPUDevice;
    function* batches(create: CreateBuffer) {
      create(64, 1);
      yield Promise.resolve();
      throw new Error('submit failed');
    }
    const run = runGpuBatches(device, batches);
    expect(popErrorScope).toHaveBeenCalledTimes(2);
    await expect(run).rejects.toThrow('submit failed');
    expect(pushErrorScope).toHaveBeenCalledTimes(4);
    expect(popErrorScope).toHaveBeenCalledTimes(4);
    expect(destroy).toHaveBeenCalledOnce();
  });

  it('releases all buffers on cancellation between batches', async () => {
    const controller = new AbortController();
    const destroy = vi.fn();
    const device = {
      pushErrorScope: vi.fn(),
      popErrorScope: async () => null,
      createBuffer: () => ({ destroy }),
    } as unknown as GPUDevice;
    function* batches(create: CreateBuffer) {
      create(64, 1);
      create(32, 1);
      yield Promise.resolve().then(() => controller.abort());
    }
    await expect(runGpuBatches(device, batches, controller.signal)).rejects.toMatchObject({
      name: 'AbortError',
    });
    expect(destroy).toHaveBeenCalledTimes(2);
  });

  it('reports the underlying GPU error when readback also fails', async () => {
    const device = {
      pushErrorScope: vi.fn(),
      popErrorScope: vi
        .fn()
        .mockResolvedValueOnce(null)
        .mockResolvedValueOnce({ message: 'out of memory' }),
    } as unknown as GPUDevice;
    function* batches() {
      yield Promise.reject(new Error('cannot map'));
    }
    await expect(runGpuBatches(device, batches)).rejects.toThrow('out of memory');
  });
});

describe.skipIf(!webGPUAvailable)('exact k-NN on WebGPU', () => {
  let device: GPUDevice;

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
    device = (await getGPUDevice())!;
  });

  afterEach(() => {
    gpuKnnSpy.mockClear();
    vi.restoreAllMocks();
  });

  async function both(
    train: Float32Array,
    dim: number,
    k: number,
    queries: Float32Array | null = null,
    opts = {}
  ) {
    const n = train.length / dim;
    const gpu = await gpuKnn(
      device,
      packRows(train, n, dim),
      k,
      queries ? packRows(queries, queries.length / dim, dim) : null,
      opts
    );
    const cpu = await cpuKnn(train, n, dim, k, queries);
    return { gpu, cpu };
  }

  it('agrees exactly with the CPU on integer data, ties included', async () => {
    for (const [n, dim, k] of [
      [300, 5, 15],
      [130, 16, 7],
      [97, 1, 10],
      [64, 33, 64],
      [40, 3, 1],
    ]) {
      const data = integerMatrix(n, dim, n + dim);
      const { gpu, cpu } = await both(data, dim, k);
      expect(Array.from(gpu.indices)).toEqual(Array.from(cpu.indices));
      expect(Array.from(gpu.dists)).toEqual(Array.from(cpu.dists));
    }
  });

  it('agrees with the CPU on float data up to near-tie swaps', async () => {
    const n = 700;
    const dim = 37;
    const k = 15;
    const data = randomMatrix(n, dim, 1);
    const { gpu, cpu } = await both(data, dim, k);
    let differing = 0;
    for (let i = 0; i < n; i++) {
      const worst = cpu.dists[i * k + k - 1];
      for (let c = 0; c < k; c++) {
        const at = i * k + c;
        // Same sorted distances, to float32 accumulation error.
        expect(Math.abs(gpu.dists[at] - cpu.dists[at])).toBeLessThan(1e-5 * cpu.dists[at] + 1e-6);
        if (gpu.indices[at] !== cpu.indices[at]) differing++;
      }
      // A neighbor only the GPU kept is as close as the CPU's last one.
      const cpuSet = new Set(cpu.indices.subarray(i * k, (i + 1) * k));
      for (const j of gpu.indices.subarray(i * k, (i + 1) * k)) {
        if (cpuSet.has(j)) continue;
        let d = 0;
        for (let c = 0; c < dim; c++) d += (data[i * dim + c] - data[j * dim + c]) ** 2;
        expect(d).toBeLessThan(worst * (1 + 1e-5));
      }
    }
    expect(differing).toBeLessThan(n * k * 0.001);
  });

  it.each(['sqeuclidean', 'manhattan'] as const)(
    '%s: stopping early on wide rows changes neither neighbors, distances nor ties',
    async (kernel) => {
      const n = 301;
      for (const dim of [32, 33, 64, 65, 130, 784]) {
        const train = clusteredIntegers(n, dim, dim);
        const queries = train.slice(20 * dim, 90 * dim);
        for (let c = 0; c < dim; c++) queries[c] += 3;
        for (const q of [null, queries]) {
          for (const opts of [{}, { tileRows: 37 }]) {
            for (const k of [2, 15, n]) {
              const gpu = await gpuKnn(
                device,
                packRows(train, n, dim),
                k,
                q && packRows(q, q.length / dim, dim),
                { ...opts, kernel }
              );
              const cpu = await cpuKnn(train, n, dim, k, q, undefined, kernel);
              expect(Array.from(gpu.indices)).toEqual(Array.from(cpu.indices));
              expect(Array.from(gpu.dists)).toEqual(Array.from(cpu.dists));
            }
          }
        }
      }
    }
  );

  it.each(['sqeuclidean', 'manhattan'] as const)(
    '%s: the first k columns of a wider search are the search for k, bit for bit',
    async (kernel) => {
      // Float data: k moves the early-exit bound, which must not affect the
      // rounding of the distances that are kept.
      const n = 400;
      const dim = 200;
      const rows = packRows(randomMatrix(n, dim, 21), n, dim);
      const wide = await gpuKnn(device, rows, 40, null, { kernel });
      const narrow = await gpuKnn(device, rows, 10, null, { kernel, tileRows: 33 });
      for (let i = 0; i < n; i++) {
        const [a, b] = [i * 40, i * 10];
        expect(Array.from(narrow.indices.subarray(b, b + 10))).toEqual(
          Array.from(wide.indices.subarray(a, a + 10))
        );
        expect(Array.from(narrow.dists.subarray(b, b + 10))).toEqual(
          Array.from(wide.dists.subarray(a, a + 10))
        );
      }
    }
  );

  it('is deterministic', async () => {
    const data = randomMatrix(500, 24, 2);
    const a = await gpuKnn(device, packRows(data, 500, 24), 20);
    const b = await gpuKnn(device, packRows(data, 500, 24), 20);
    expect(Array.from(b.indices)).toEqual(Array.from(a.indices));
    expect(Array.from(b.dists)).toEqual(Array.from(a.dists));
  });

  it('gives the same lists for any tiling of training rows and dispatch size', async () => {
    const n = 211;
    const dim = 9;
    const k = 12;
    const data = integerMatrix(n, dim, 3);
    const { gpu: ref, cpu } = await both(data, dim, k);
    expect(Array.from(ref.indices)).toEqual(Array.from(cpu.indices));
    for (const opts of [
      { tileRows: 1 },
      { tileRows: 7 },
      { tileRows: 64 },
      { tileRows: 210 },
      { workPerDispatch: 1 }, // one workgroup of rows per dispatch
      { tileRows: 13, workPerDispatch: 1 },
    ]) {
      const got = await gpuKnn(device, packRows(data, n, dim), k, null, opts);
      expect(Array.from(got.indices)).toEqual(Array.from(ref.indices));
      expect(Array.from(got.dists)).toEqual(Array.from(ref.dists));
    }
  });

  it('searches separate queries, and covers k = 1 and k = n', async () => {
    const dim = 7;
    const train = integerMatrix(150, dim, 4);
    const queries = integerMatrix(70, dim, 5);
    for (const k of [1, 9, 150]) {
      const { gpu, cpu } = await both(train, dim, k, queries, { tileRows: 40 });
      expect(Array.from(gpu.indices)).toEqual(Array.from(cpu.indices));
      expect(Array.from(gpu.dists)).toEqual(Array.from(cpu.dists));
    }
    for (const k of [1, 150]) {
      const { gpu, cpu } = await both(train, dim, k);
      expect(Array.from(gpu.indices)).toEqual(Array.from(cpu.indices));
    }
  });

  it('streams inputs and results in bounded buffers, preserving global indices and ties', async () => {
    const train = integerMatrix(113, 9, 42);
    // 17 inputs per upload. k = 51 gives only five output rows per batch.
    // The last upload and readback have different sizes from earlier ones.
    const bufferBytes = 17 * 64;
    const create = vi.spyOn(device, 'createBuffer');
    for (const queries of [null, integerMatrix(19, 9, 43)]) {
      for (const k of [1, 15, 51, 113]) {
        const { gpu, cpu } = await both(train, 9, k, queries, { bufferBytes, tileRows: 5 });
        expect(Array.from(gpu.indices)).toEqual(Array.from(cpu.indices));
        expect(Array.from(gpu.dists)).toEqual(Array.from(cpu.dists));
      }
    }
    expect(Math.max(...create.mock.calls.map(([desc]) => desc.size))).toBe(bufferBytes);
  });

  it('pads wide rows in bounded scratch chunks without retaining a padded matrix', async () => {
    const dim = 1025;
    const train = integerMatrix(1025, dim, 31);
    const queries = integerMatrix(3, dim, 32);
    expect(packRows(train, 1025, dim).data).toBe(train);
    // Aim the last query at the last row, beyond the first 4 MiB upload.
    queries.set(train.subarray(-dim), 2 * dim);
    const { gpu, cpu } = await both(train, dim, 5, queries);
    expect(Array.from(gpu.indices)).toEqual(Array.from(cpu.indices));
    expect(Array.from(gpu.dists)).toEqual(Array.from(cpu.dists));
    expect(gpu.indices[10]).toBe(1024);
  });

  it('can reuse a resident training matrix across smaller query batches', async () => {
    const train = integerMatrix(65, 2, 37);
    for (const queries of [null, integerMatrix(141, 2, 38)]) {
      const { gpu, cpu } = await both(train, 2, 65, queries, { bufferBytes: 65 * 64 });
      expect(Array.from(gpu.indices)).toEqual(Array.from(cpu.indices));
      expect(Array.from(gpu.dists)).toEqual(Array.from(cpu.dists));
    }
  });

  it('honors cancellation between batches and releases the buffers', async () => {
    const rows = packRows(integerMatrix(60, 3, 8), 60, 3);
    const controller = new AbortController();
    const create = vi.spyOn(device, 'createBuffer');
    const submit = device.queue.submit.bind(device.queue);
    vi.spyOn(device.queue, 'submit').mockImplementationOnce((commands) => {
      submit(commands);
      controller.abort(new Error('stop streaming'));
    });
    await expect(
      gpuKnn(device, rows, 3, null, { signal: controller.signal, bufferBytes: 512 })
    ).rejects.toThrow('stop streaming');
    expect(create.mock.results.length).toBeGreaterThan(0);
    for (const result of create.mock.results) {
      if (result.type === 'return') expect(result.value.mapState).toBe('unmapped');
    }
  });

  it('refuses a single row beyond the device limits before touching the device', async () => {
    const small = { limits: { maxStorageBufferBindingSize: 1024, maxBufferSize: 1024 } };
    await expect(
      gpuKnn(small as unknown as GPUDevice, packRows(randomMatrix(100, 257, 1), 100, 257), 5)
    ).rejects.toThrow(/exceeds the device's storage buffer limit \(1024 bytes\)/);
  });

  describe('computeKnn', () => {
    it("'auto' uses the GPU from AUTO_GPU_KNN_MIN_WORK multiply-adds", async () => {
      expect(resolveKnnBackend('auto', AUTO_GPU_KNN_MIN_WORK - 1)).toBe('cpu');
      expect(resolveKnnBackend('auto', AUTO_GPU_KNN_MIN_WORK)).toBe('gpu');

      const small = randomMatrix(200, 8, 1);
      const r = await computeKnn({ train: small, n: 200, dim: 8, k: 10, backend: 'auto' });
      expect(r.backend).toBe('cpu');
      expect(gpuKnnSpy).not.toHaveBeenCalled();

      const n = 2000;
      const dim = 32;
      expect(knnWork(n, dim, null)).toBeGreaterThanOrEqual(AUTO_GPU_KNN_MIN_WORK);
      const big = randomMatrix(n, dim, 2);
      const g = await computeKnn({ train: big, n, dim, k: 15, backend: 'auto' });
      expect(g.backend).toBe('gpu');
      expect(gpuKnnSpy).toHaveBeenCalledTimes(1);
    });

    it("'auto' keeps a few queries on the CPU, however large the training set", async () => {
      const enough = AUTO_GPU_KNN_MIN_QUERIES;
      expect(resolveKnnBackend('auto', 1e12, 1)).toBe('cpu');
      expect(resolveKnnBackend('auto', 1e12, enough - 1)).toBe('cpu');
      expect(resolveKnnBackend('auto', 1e12, enough)).toBe('gpu');
      expect(resolveKnnBackend('auto', AUTO_GPU_KNN_MIN_WORK - 1, enough)).toBe('cpu');
      expect(resolveKnnBackend('gpu', 1, 1)).toBe('gpu');

      const n = 5000;
      const dim = Math.ceil(AUTO_GPU_KNN_MIN_WORK / (n * (enough - 1)));
      const train = randomMatrix(n, dim, 12);
      const search = { train, n, dim, k: 5 };
      const few = train.slice(0, (enough - 1) * dim);
      expect(knnWork(n, dim, enough - 1)).toBeGreaterThanOrEqual(AUTO_GPU_KNN_MIN_WORK);
      expect((await computeKnn({ ...search, queries: few, backend: 'auto' })).backend).toBe('cpu');
      expect(gpuKnnSpy).not.toHaveBeenCalled();
      expect((await computeKnn({ ...search, queries: few, backend: 'gpu' })).backend).toBe('gpu');
      const more = train.slice(0, enough * dim);
      expect((await computeKnn({ ...search, queries: more, backend: 'auto' })).backend).toBe('gpu');
    });

    it("'gpu' runs small searches on the GPU, 'cpu' never does", async () => {
      const data = randomMatrix(50, 3, 1);
      const g = await computeKnn({ train: data, n: 50, dim: 3, k: 5, backend: 'gpu' });
      expect(g.backend).toBe('gpu');
      const c = await computeKnn({ train: data, n: 50, dim: 3, k: 5, backend: 'cpu' });
      expect(c.backend).toBe('cpu');
      expect(gpuKnnSpy).toHaveBeenCalledTimes(1);
      expect(Array.from(g.indices)).toEqual(Array.from(c.indices));
    });

    it("'auto' falls back to the CPU when the GPU search fails; 'gpu' reports it", async () => {
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const data = integerMatrix(2000, 32, 6);
      const search = { train: data, n: 2000, dim: 32, k: 10 };

      gpuKnnSpy.mockRejectedValueOnce(new Error('device lost'));
      const r = await computeKnn({ ...search, backend: 'auto' });
      expect(r.backend).toBe('cpu');
      expect(warn).toHaveBeenCalledWith(
        'WebGPU k-NN failed, falling back to CPU:',
        expect.any(Error)
      );
      const cpu = await computeKnn({ ...search, backend: 'cpu' });
      expect(Array.from(r.indices)).toEqual(Array.from(cpu.indices));

      gpuKnnSpy.mockRejectedValueOnce(new Error('device lost'));
      await expect(computeKnn({ ...search, backend: 'gpu' })).rejects.toThrow(
        "UMAP: backend 'gpu' was requested but WebGPU failed: device lost"
      );
    });

    it('values that would overflow float32 squared distances stay off the GPU', async () => {
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const data = randomMatrix(20, 4, 1).map((v) => v * 1e19);
      await expect(
        computeKnn({ train: data, n: 20, dim: 4, k: 3, backend: 'gpu' })
      ).rejects.toThrow(/overflow float32 squared distances/);
      expect(gpuKnnSpy).not.toHaveBeenCalled();

      // 'auto' (forced past the size threshold by the GPU check) computes it in float64.
      const big = new Float32Array(2000 * 32).map((_, i) => ((i * 7919) % 1000) * 1e17);
      const r = await computeKnn({ train: big, n: 2000, dim: 32, k: 5, backend: 'auto' });
      expect(r.backend).toBe('cpu');
      expect(warn).toHaveBeenCalledTimes(1);
      expect(r.distances.every((d) => Number.isFinite(d))).toBe(true);
    });

    it('returns Euclidean distances for queries', async () => {
      const dim = 6;
      const train = randomMatrix(300, dim, 7);
      const queries = randomMatrix(20, dim, 8);
      const g = await computeKnn({ train, n: 300, dim, k: 8, queries, backend: 'gpu' });
      const c = await computeKnn({ train, n: 300, dim, k: 8, queries, backend: 'cpu' });
      expect(g).toMatchObject({ nRows: 20, k: 8, backend: 'gpu' });
      for (let i = 0; i < g.distances.length; i++) {
        expect(g.distances[i]).toBeCloseTo(c.distances[i], 5);
      }
    });
  });

  describe('metrics', () => {
    async function onBoth(
      train: Float32Array,
      dim: number,
      k: number,
      metric: UMAPMetric,
      queries?: Float32Array
    ) {
      const search = { train, n: train.length / dim, dim, k, queries, metric };
      const gpu = await computeKnn({ ...search, backend: 'gpu' });
      const cpu = await computeKnn({ ...search, backend: 'cpu' });
      expect(gpu.backend).toBe('gpu');
      return { gpu, cpu };
    }

    /**
     * Same distances to float32 accumulation error, and the same neighbors
     * except for swaps of near-equal distances.
     */
    function expectNearlyEqual(
      gpu: Awaited<ReturnType<typeof computeKnn>>,
      cpu: Awaited<ReturnType<typeof computeKnn>>,
      train: Float32Array,
      dim: number,
      metric: UMAPMetric,
      queries?: Float32Array,
      maxSwapRate = 0.001
    ) {
      const { k, nRows } = cpu;
      const tol = (d: number) => 2e-5 * d + 1e-6;
      let differing = 0;
      for (let i = 0; i < nRows; i++) {
        const q = (queries ?? train).subarray(i * dim, (i + 1) * dim);
        for (let c = 0; c < k; c++) {
          const at = i * k + c;
          expect(Math.abs(gpu.distances[at] - cpu.distances[at])).toBeLessThan(
            tol(cpu.distances[at])
          );
          const j = gpu.indices[at];
          if (j === cpu.indices[at]) continue;
          differing++;
          const d = metricDistance(q, train.subarray(j * dim, (j + 1) * dim), metric);
          expect(Math.abs(d - cpu.distances[at])).toBeLessThan(2 * tol(cpu.distances[at]));
        }
      }
      expect(differing).toBeLessThan(nRows * k * maxSwapRate + 1);
    }

    it.each(METRICS)('%s: agrees with the CPU up to near-tie swaps', async (metric) => {
      for (const [n, dim, k] of [
        [700, 37, 15],
        [97, 1, 10],
        [64, 16, 64],
      ]) {
        const data = randomMatrix(n, dim, n + dim);
        const { gpu, cpu } = await onBoth(data, dim, k, metric);
        expectNearlyEqual(gpu, cpu, data, dim, metric);
        for (let i = 0; i < n; i++) {
          expect(gpu.indices[i * k]).toBe(i);
          expect(gpu.distances[i * k]).toBe(0);
        }
      }
    });

    it.each(METRICS)('%s: queries, k = 1 and k = n', async (metric) => {
      const dim = 7;
      const train = randomMatrix(150, dim, 4);
      const queries = randomMatrix(70, dim, 5);
      for (const k of [1, 9, 150]) {
        const { gpu, cpu } = await onBoth(train, dim, k, metric, queries);
        expectNearlyEqual(gpu, cpu, train, dim, metric, queries);
      }
    });

    it.each(METRICS)('%s: is deterministic', async (metric) => {
      const data = randomMatrix(500, 24, 2);
      const search = { train: data, n: 500, dim: 24, k: 20, backend: 'gpu' as const, metric };
      const a = await computeKnn(search);
      const b = await computeKnn(search);
      expect(Array.from(b.indices)).toEqual(Array.from(a.indices));
      expect(Array.from(b.distances)).toEqual(Array.from(a.distances));
    });

    it('manhattan on integer data: exactly the CPU lists, for any tiling', async () => {
      const n = 211;
      const dim = 9;
      const k = 12;
      const data = integerMatrix(n, dim, 3);
      const cpu = await cpuKnn(data, n, dim, k, null, undefined, 'manhattan');
      for (const opts of [
        {},
        { tileRows: 1 },
        { tileRows: 13, workPerDispatch: 1 },
        { tileRows: 210 },
      ]) {
        const got = await gpuKnn(device, packRows(data, n, dim), k, null, {
          ...opts,
          kernel: 'manhattan',
        });
        expect(Array.from(got.indices)).toEqual(Array.from(cpu.indices));
        expect(Array.from(got.dists)).toEqual(Array.from(cpu.dists));
      }
      // The Euclidean kernel on the same device still gives squared distances.
      const sq = await gpuKnn(device, packRows(data, n, dim), k);
      const sqCpu = await cpuKnn(data, n, dim, k);
      expect(Array.from(sq.dists)).toEqual(Array.from(sqCpu.dists));
    });

    it('manhattan on integer data: queries, k = 1 and k = n, ties included', async () => {
      const dim = 7;
      const train = integerMatrix(150, dim, 4);
      const queries = integerMatrix(70, dim, 5);
      for (const k of [1, 9, 150]) {
        const gpu = await gpuKnn(device, packRows(train, 150, dim), k, packRows(queries, 70, dim), {
          tileRows: 40,
          kernel: 'manhattan',
        });
        const cpu = await cpuKnn(train, 150, dim, k, queries, undefined, 'manhattan');
        expect(Array.from(gpu.indices)).toEqual(Array.from(cpu.indices));
        expect(Array.from(gpu.dists)).toEqual(Array.from(cpu.dists));
      }
    });

    it.each(['cosine', 'correlation'] as const)(
      '%s: zero and constant rows, in training rows and queries',
      async (metric) => {
        const dim = 5;
        const train = randomMatrix(60, dim, 8);
        train.fill(0, 3 * dim, 4 * dim); // zero row
        train.fill(0.75, 10 * dim, 11 * dim); // constant row
        train.fill(0, 20 * dim, 21 * dim); // zero row
        const { gpu, cpu } = await onBoth(train, dim, 60, metric);
        // Every other row is at 1 ± ~1e-7 from a degenerate row: their order
        // is float32 rounding on either backend, so any number of swaps.
        expectNearlyEqual(gpu, cpu, train, dim, metric, undefined, Infinity);
        // The degenerate rows list each other at 0: the zero rows, and under
        // correlation the constant row too.
        const twins = metric === 'cosine' ? [3, 20] : [3, 10, 20];
        expect(Array.from(gpu.indices.subarray(3 * 60, 3 * 60 + twins.length))).toEqual(twins);
        expect(Array.from(gpu.distances.subarray(3 * 60, 3 * 60 + twins.length))).toEqual(
          twins.map(() => 0)
        );

        // Zero queries against training rows without any.
        const clean = randomMatrix(60, dim, 9);
        const queries = randomMatrix(4, dim, 10);
        queries.fill(0, 0, dim);
        const q = await onBoth(clean, dim, 60, metric, queries);
        for (let c = 0; c < 60; c++) expect(Math.abs(q.gpu.distances[c] - 1)).toBeLessThan(1e-6);
        expectNearlyEqual(q.gpu, q.cpu, clean, dim, metric, queries, Infinity);
      }
    );

    it('compiles one pipeline per distance loop, cached per device', async () => {
      const sq = getKnnPipeline(device);
      const l1 = getKnnPipeline(device, 'manhattan');
      expect(getKnnPipeline(device, 'sqeuclidean')).toBe(sq);
      expect(getKnnPipeline(device, 'manhattan')).toBe(l1);
      expect(await l1).not.toBe(await sq);
    });

    it('the overflow guard follows the metric', async () => {
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
      // Squared differences of 2e19 overflow float32; their sum does not.
      const large = randomMatrix(20, 4, 1).map((v) => v * 1e19);
      const search = { train: large, n: 20, dim: 4, k: 3, backend: 'gpu' as const };
      await expect(computeKnn(search)).rejects.toThrow(/overflow float32 squared distances/);
      expect((await computeKnn({ ...search, metric: 'manhattan' })).backend).toBe('gpu');
      // Unit rows cannot overflow.
      expect((await computeKnn({ ...search, metric: 'cosine' })).backend).toBe('gpu');
      expect((await computeKnn({ ...search, metric: 'correlation' })).backend).toBe('gpu');

      const huge = Float32Array.from({ length: 80 }, (_, i) => (i % 2 ? 1e38 : -1e38));
      await expect(computeKnn({ ...search, train: huge, metric: 'manhattan' })).rejects.toThrow(
        /overflow float32 Manhattan distances/
      );
      const auto = await computeKnn({
        ...search,
        train: huge,
        metric: 'manhattan',
        backend: 'auto',
      });
      expect(auto.distances.every((d) => !Number.isNaN(d))).toBe(true);
      expect(warn).not.toHaveBeenCalled();
    });

    it.each(METRICS)(
      "%s: 'auto' falls back to the CPU when the GPU search fails",
      async (metric) => {
        const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
        const data = randomMatrix(2000, 32, 6);
        const search = { train: data, n: 2000, dim: 32, k: 10, metric };
        gpuKnnSpy.mockRejectedValueOnce(new Error('device lost'));
        const r = await computeKnn({ ...search, backend: 'auto' });
        expect(r.backend).toBe('cpu');
        expect(warn).toHaveBeenCalledTimes(1);
        const cpu = await computeKnn({ ...search, backend: 'cpu' });
        expect(Array.from(r.indices)).toEqual(Array.from(cpu.indices));
        expect(Array.from(r.distances)).toEqual(Array.from(cpu.distances));
        const g = await computeKnn({ ...search, backend: 'auto' });
        expect(g.backend).toBe('gpu');
        expect(gpuKnnSpy.mock.calls.at(-1)![4]).toMatchObject({
          kernel: metric === 'manhattan' ? 'manhattan' : 'sqeuclidean',
        });
      }
    );
  });
});
