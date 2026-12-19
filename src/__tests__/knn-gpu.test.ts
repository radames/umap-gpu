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
import { cpuKnn } from '../fallback/cpu-knn';
import { computeKnn, AUTO_GPU_KNN_MIN_WORK, knnWork, resolveKnnBackend } from '../knn';
import { getGPUDevice } from '../gpu/device';
import { makeRng } from '../rng';

const webGPUAvailable: boolean = (globalThis as Record<string, unknown>).__webGPUAvailable === true;
const gpuKnnSpy = vi.mocked(gpuKnn);

function randomMatrix(n: number, dim: number, seed: number): Float32Array {
  const rng = makeRng(seed);
  const out = new Float32Array(n * dim);
  for (let i = 0; i < out.length; i++) out[i] = rng() * 2 - 1;
  return out;
}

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
      expect(Array.from(gpu.sqDistances)).toEqual(Array.from(cpu.sqDistances));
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
      const worst = cpu.sqDistances[i * k + k - 1];
      for (let c = 0; c < k; c++) {
        const at = i * k + c;
        // Same sorted distances, to float32 accumulation error.
        expect(Math.abs(gpu.sqDistances[at] - cpu.sqDistances[at])).toBeLessThan(
          1e-5 * cpu.sqDistances[at] + 1e-6
        );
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

  it('is deterministic', async () => {
    const data = randomMatrix(500, 24, 2);
    const a = await gpuKnn(device, packRows(data, 500, 24), 20);
    const b = await gpuKnn(device, packRows(data, 500, 24), 20);
    expect(Array.from(b.indices)).toEqual(Array.from(a.indices));
    expect(Array.from(b.sqDistances)).toEqual(Array.from(a.sqDistances));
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
      expect(Array.from(got.sqDistances)).toEqual(Array.from(ref.sqDistances));
    }
  });

  it('searches separate queries, and covers k = 1 and k = n', async () => {
    const dim = 7;
    const train = integerMatrix(150, dim, 4);
    const queries = integerMatrix(70, dim, 5);
    for (const k of [1, 9, 150]) {
      const { gpu, cpu } = await both(train, dim, k, queries, { tileRows: 40 });
      expect(Array.from(gpu.indices)).toEqual(Array.from(cpu.indices));
      expect(Array.from(gpu.sqDistances)).toEqual(Array.from(cpu.sqDistances));
    }
    for (const k of [1, 150]) {
      const { gpu, cpu } = await both(train, dim, k);
      expect(Array.from(gpu.indices)).toEqual(Array.from(cpu.indices));
    }
  });

  it('refuses buffers beyond the device limits before touching the device', async () => {
    const small = { limits: { maxStorageBufferBindingSize: 1024, maxBufferSize: 1024 } };
    await expect(
      gpuKnn(small as unknown as GPUDevice, packRows(randomMatrix(100, 4, 1), 100, 4), 5)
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
});
