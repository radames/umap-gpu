import { beforeAll, describe, expect, it, vi } from 'vitest';
import { computeKnn, useDescent } from '../knn';
import { cpuDescent, descentPlan } from '../nn-descent';
import { cpuKnn } from '../fallback/cpu-knn';
import { METRICS, metricDistance } from '../metric';
import { makeRng } from '../rng';
import { getGPUDevice } from '../gpu/device';
import { gpuDescent } from '../gpu/nn-descent';
import { UMAP } from '../index';

const gpu = (globalThis as Record<string, unknown>).__webGPUAvailable === true;
const rng = makeRng(28);
const n = 1403;
const dim = 17;
const k = 15;
const train = Float32Array.from({ length: n * dim }, () => rng() - 0.5);
const KERNELS = ['sqeuclidean', 'manhattan'] as const;
const common = { n, dim, k, train, algorithm: 'nn-descent', seed: 101 } as const;

describe('training search selection', () => {
  it('keeps exact search for small graphs and wide neighborhoods', () => {
    expect(useDescent('auto', 4095, 15, 'cpu')).toBe(false);
    expect(useDescent('auto', 4096, 15, 'cpu')).toBe(true);
    expect(useDescent('auto', 4096, 50, 'cpu')).toBe(false);
    expect(useDescent('auto', 32768, 15, 'gpu')).toBe(false);
    expect(useDescent('auto', 65536, 15, 'gpu')).toBe(true);
    expect(useDescent('auto', 100000, 100, 'gpu')).toBe(false);
    expect(useDescent('exact', 100000, 15, 'gpu')).toBe(false);
    expect(useDescent('nn-descent', 100, 5, 'gpu')).toBe(true);
  });

  it('invalidates the training cache only on relevant changes', async () => {
    const model = new UMAP({
      nNeighbors: 8,
      maxNeighbors: k,
      seed: 4,
      backend: 'cpu',
      init: 'random',
      nEpochs: 0,
    });
    expect(model.activeKnnAlgorithm).toBeNull();
    await model.fit({ data: train.subarray(0, 211 * dim), dim });
    expect(model.activeKnnAlgorithm).toBe('exact');
    expect(() => model.setParams({ knnAlgorithm: 'bad' as never })).toThrow(/knnAlgorithm/);
    model.setParams({ knnAlgorithm: 'nn-descent' });
    expect(model.isFinished).toBe(false);
    await model.step();
    expect(model.activeKnnAlgorithm).toBe('nn-descent');
    model.setParams({ seed: 3 });
    expect(model.isFinished).toBe(false);
    await model.step();
    model.setParams({ nNeighbors: 10 });
    await model.step();
    expect(model.activeKnnAlgorithm).toBe('nn-descent');
    model.setParams({ knnAlgorithm: 'exact' });
    await model.step();
    expect(model.activeKnnAlgorithm).toBe('exact');
    model.dispose();
    expect(model.activeKnnAlgorithm).toBeNull();
  });

  it('keeps exact queries and aborts an in-progress CPU search without replacing the model', async () => {
    const result = await computeKnn({
      ...common,
      backend: 'cpu',
      queries: train.subarray(0, dim * 3),
    });
    expect(result.algorithm).toBe('exact');
    const model = new UMAP({
      backend: 'cpu',
      knnAlgorithm: 'nn-descent',
      nEpochs: 0,
      init: 'random',
    });
    await model.fit([[0], [1], [2]]);
    const before = model.embedding;
    const controller = new AbortController();
    const fit = model.fit(
      { data: new Float32Array(12000 * dim), dim },
      { signal: controller.signal }
    );
    setTimeout(() => controller.abort(), 0);
    await expect(fit).rejects.toMatchObject({ name: 'AbortError' });
    expect(model.embedding).toBe(before);
  });
});

for (const backend of ['cpu', 'gpu'] as const) {
  describe.skipIf(backend === 'gpu' && !gpu)(backend + ' neighbor descent', () => {
    beforeAll(async () => {
      if (backend === 'gpu') {
        const { create } = await import('webgpu');
        if (typeof navigator === 'undefined')
          Object.defineProperty(globalThis, 'navigator', { value: {}, configurable: true });
        Object.defineProperty(navigator, 'gpu', { value: create([]), configurable: true });
      }
    });

    it.each(METRICS)(
      'recovers exact %s neighbors and reports their true distances',
      async (metric) => {
        const approx = await computeKnn({ ...common, backend, metric });
        const sample = 128;
        const truth = await computeKnn({
          ...common,
          metric,
          backend: 'cpu',
          algorithm: 'exact',
          queries: train.subarray(0, sample * dim),
        });
        let hits = 0,
          error = 0;
        expect(approx.backend).toBe(backend);
        expect(approx.algorithm).toBe('nn-descent');
        for (let i = 0; i < sample; i++) {
          const ids = approx.indices.subarray(i * k, (i + 1) * k);
          expect(ids[0]).toBe(i);
          expect(new Set(ids).size).toBe(k);
          const x = train.subarray(i * dim, (i + 1) * dim);
          for (let j = 1; j < k; j++) {
            const idx = ids[j];
            const d = metricDistance(x, train.subarray(idx * dim, (idx + 1) * dim), metric);
            error = Math.max(error, Math.abs(d - approx.distances[i * k + j]));
            if (ids.includes(truth.indices[i * k + j])) hits++;
          }
        }
        expect(error).toBeLessThan(2e-5);
        expect(hits / (sample * (k - 1))).toBeGreaterThan(0.96);
      }
    );

    it('sorts ties by index, keeps self first and reproduces seeded results', async () => {
      const args = { ...common, backend, n: 251, k: 50, train: new Float32Array(251 * dim) };
      const a = await computeKnn(args);
      const b = await computeKnn(args);
      expect(a.indices).toEqual(b.indices);
      for (let i = 0; i < args.n; i++) {
        const ids = a.indices.subarray(i * args.k, (i + 1) * args.k);
        expect(ids[0]).toBe(i);
        expect(new Set(ids).size).toBe(args.k);
        expect(ids.subarray(1)).toEqual(ids.slice(1).sort());
      }
    });

    it('matches seeded fit and stepped layouts', async () => {
      const opts = {
        backend,
        knnAlgorithm: 'nn-descent',
        seed: 8,
        nEpochs: 20,
        init: 'random',
      } as const;
      const input = { data: train.subarray(0, 350 * dim), dim };
      const direct = await new UMAP(opts).fit_transform(input);
      const model = new UMAP(opts);
      await model.initializeFit(input);
      while (!model.isFinished) await model.step(3);
      expect(model.embedding).toEqual(direct);
      expect(
        (await model.transform({ data: train.subarray(0, 3 * dim), dim })).every(Number.isFinite)
      ).toBe(true);
    });

    if (backend === 'cpu')
      it.each(KERNELS)("returns the exact search's %s distances bit for bit", async (kernel) => {
        // Every remainder of the unrolled loop, below and above its early exit.
        for (const dim of [1, 2, 3, 4, 17, 66, 71]) {
          const n = 300;
          const data = train.subarray(0, n * dim);
          const plan = await descentPlan(data, n, dim, k, 5, async () => {});
          const approx = await cpuDescent(data, dim, k, kernel, plan, async () => {});
          const exact = await cpuKnn(data, n, dim, n, null, undefined, kernel);
          for (let i = 0; i < n; i++) {
            const truth = new Map<number, number>();
            for (let e = i * n; e < (i + 1) * n; e++) truth.set(exact.indices[e], exact.dists[e]);
            for (let e = i * k; e < (i + 1) * k; e++) {
              expect(approx.dists[e]).toBe(truth.get(approx.indices[e]));
            }
          }
        }
      });

    if (backend === 'gpu')
      it.each(KERNELS)(
        'returns the same %s lists from the wide and narrow loops',
        async (kernel) => {
          const device = (await getGPUDevice())!;
          const plan = await descentPlan(train, n, dim, k, 5, async () => {});
          // Zero columns change the loops, not the distances. More rows than
          // slots in the shader's table of seen candidates forces evictions.
          const wideDim = 16 * 16 + 1;
          const wide = new Float32Array(n * wideDim);
          for (let i = 0; i < n; i++) {
            wide.set(train.subarray(i * dim, (i + 1) * dim), i * wideDim);
          }
          const spy = vi.spyOn(device, 'createComputePipelineAsync');
          const a = await gpuDescent(device, train, dim, k, kernel, plan);
          const b = await gpuDescent(device, wide, wideDim, k, kernel, plan);
          expect(spy.mock.lastCall![0].compute.constants).toMatchObject({ WIDE: 1 });
          spy.mockRestore();
          expect(b).toEqual(a);
        }
      );

    if (backend === 'gpu')
      it.each([160, 272])(
        'spans four storage buffers and rejects when even four cannot hold the input (%i dimensions)',
        async (dim) => {
          const device = (await getGPUDevice())!;
          const n = 103;
          const data = Float32Array.from({ length: n * dim }, () => rng());
          const plan = await descentPlan(data, n, dim, k, 5, async () => {});
          const search = (limit: number) =>
            gpuDescent(device, data, dim, k, 'sqeuclidean', plan, undefined, limit);
          const one = await search(Infinity);
          const four = await search(26 * dim * 4);
          expect(four).toEqual(one);
          await expect(search(25 * dim * 4)).rejects.toThrow(/storage buffer limit/);
        }
      );
  });
}
