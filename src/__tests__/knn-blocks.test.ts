/**
 * The block search of `gpu/knn-blocks.ts` must return the lists of the plain
 * exact search bit for bit, whatever the data: it only skips distances.
 */
import { beforeAll, describe, expect, it, vi } from 'vitest';

import { getGPUDevice } from '../gpu/device';
import { gpuKnn, packRows } from '../gpu/knn';
import { blockOrder, gpuBlockKnn, useBlocks } from '../gpu/knn-blocks';
import { computeKnn } from '../knn';
import { METRICS } from '../metric';
import { makeRng } from '../rng';
import { clusteredIntegers, installWebGPU, movingSurface, randomMatrix } from './test-helpers';

const gpu = (globalThis as Record<string, unknown>).__webGPUAvailable === true;
const now = async () => {};

function clusters(n: number, dim: number, seed: number): Float32Array {
  const rng = makeRng(seed);
  const centres = randomMatrix(12, dim, seed + 1);
  return Float32Array.from({ length: n * dim }, (_, i) => {
    const c = Math.floor(i / dim) % 12;
    return 50 * centres[c * dim + (i % dim)] + (c + 1) * 0.05 * (rng() - rng());
  });
}

const DATA: [string, (n: number, dim: number) => Float32Array][] = [
  ['random', (n, dim) => randomMatrix(n, dim, 3)],
  ['clustered', (n, dim) => clusters(n, dim, 4)],
  ['a surface', (n, dim) => movingSurface(2, n, dim)],
  ['many ties and copies', (n, dim) => clusteredIntegers(n, dim, 5)],
  ['identical points', (n, dim) => new Float32Array(n * dim).fill(0.3)],
  [
    'one far outlier',
    (n, dim) => {
      const data = randomMatrix(n, dim, 6);
      data[7 * dim] = 1e6;
      return data;
    },
  ],
  [
    // Copies of a point in twos, fewer than k.
    'pairs',
    (n, dim) => {
      const data = randomMatrix(n, dim, 7);
      data.copyWithin(Math.ceil(n / 2) * dim, 0, Math.floor(n / 2) * dim);
      return data;
    },
  ],
];

describe('blockOrder', () => {
  it('is a permutation, with copies of a point in ascending order', async () => {
    for (const [, make] of DATA) {
      const order = await blockOrder(make(1000, 3), 1000, 3, 64, now);
      expect([...order].sort((a, b) => a - b)).toEqual(Array.from({ length: 1000 }, (_, i) => i));
    }
    const same = await blockOrder(new Float32Array(3000), 1000, 3, 64, now);
    expect([...same]).toEqual(Array.from({ length: 1000 }, (_, i) => i));
  });
});

describe.skipIf(!gpu)('block search', () => {
  let device: GPUDevice;
  beforeAll(async () => {
    await installWebGPU();
    device = (await getGPUDevice())!;
  });

  describe.each(['sqeuclidean', 'manhattan'] as const)('%s', (kernel) => {
    it.each(DATA)('equals the plain search: %s', async (_, make) => {
      for (const [n, dim, k] of [
        [2, 1, 2],
        [63, 3, 63],
        [65, 2, 15],
        [700, 3, 100],
        [1500, 3, 8],
        [1500, 4, 15],
        [1500, 5, 1],
        [1500, 8, 15],
        [1100, 16, 15],
      ]) {
        const data = make(n, dim);
        const expected = await gpuKnn(device, packRows(data, n, dim), k, null, { kernel });
        const got = await gpuBlockKnn(device, data, n, dim, k, kernel, now);
        expect(got.indices, `${n} ${dim} ${k}`).toEqual(expected.indices);
        expect(got.dists, `${n} ${dim} ${k}`).toEqual(expected.dists);
      }
    });
  });

  it.each(METRICS)('serves computeKnn with the distances of the CPU: %s', async (metric) => {
    const n = 4200;
    for (const [, make] of DATA) {
      const train = make(n, 3);
      const search = { train, n, dim: 3, k: 12, metric } as const;
      expect(useBlocks(device, n, 3, 12)).toBe(true);
      const a = await computeKnn({ ...search, backend: 'gpu' });
      const b = await computeKnn({ ...search, backend: 'cpu' });
      expect(a).toMatchObject({ backend: 'gpu', algorithm: 'exact' });
      let error = 0;
      for (let i = 0; i < n * 12; i++) {
        const scale = Math.max(
          metric === 'euclidean' || metric === 'manhattan' ? b.distances[i] : 1,
          1e-6
        );
        error = Math.max(error, Math.abs(a.distances[i] - b.distances[i]) / scale);
      }
      expect(error).toBeLessThan(1e-6);
    }
  });

  it('is used only for few dimensions, many points and lists that fit', () => {
    expect(useBlocks(device, 4096, 8, 15)).toBe(true);
    expect(useBlocks(device, 4095, 8, 15)).toBe(false);
    expect(useBlocks(device, 4096, 9, 15)).toBe(false);
    const small = { limits: { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 28 } };
    expect(useBlocks(small as unknown as GPUDevice, 20_000, 3, 15)).toBe(false);
  });

  it('stops when aborted and destroys its buffers', async () => {
    const created: { destroy: ReturnType<typeof vi.spyOn> }[] = [];
    const createBuffer = device.createBuffer.bind(device);
    const spy = vi.spyOn(device, 'createBuffer').mockImplementation((d) => {
      const buffer = createBuffer(d);
      created.push({ destroy: vi.spyOn(buffer, 'destroy') });
      return buffer;
    });
    const controller = new AbortController();
    const data = randomMatrix(5000, 3, 1);
    const run = gpuBlockKnn(device, data, 5000, 3, 5, 'sqeuclidean', now, controller.signal);
    await vi.waitFor(() => expect(created.length).toBeGreaterThan(0), { interval: 0 });
    controller.abort();
    await expect(run).rejects.toMatchObject({ name: 'AbortError' });
    spy.mockRestore();
    for (const { destroy } of created) expect(destroy).toHaveBeenCalled();
  });
});
