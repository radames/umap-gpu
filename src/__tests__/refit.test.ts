/**
 * Re-fitting new data from the previous model (`RefitOptions`): refined and
 * reused neighbor lists, and starting from the previous embedding.
 */
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';

vi.mock('../knn', async (importOriginal) => {
  const mod = await importOriginal<typeof import('../knn')>();
  return { ...mod, computeKnn: vi.fn(mod.computeKnn) };
});

import { UMAP } from '../index';
import type { RefitOptions, UMAPOptions } from '../index';
import { computeKnn } from '../knn';
import type { KnnLists } from '../knn';
import type { FuzzyGraph } from '../fuzzy-set';
import { METRICS, metricDistance } from '../metric';
import type { UMAPMetric } from '../metric';
import { getGPUDevice } from '../gpu/device';
import { clusteredIntegers, installWebGPU, movingSurface, randomMatrix } from './test-helpers';

const gpu = (globalThis as Record<string, unknown>).__webGPUAvailable === true;
const n = 900;
const dim = 12;
const k = 15;

const frame = (t: number, points = n, width = dim) => movingSurface(t, points, width);

interface Stages {
  _knnStage: { knn: KnnLists };
  _graphStage: { graph: FuzzyGraph };
}
const lists = (model: UMAP) => (model as unknown as Stages)._knnStage.knn;
const graph = (model: UMAP) => (model as unknown as Stages)._graphStage.graph;
const at = (data: Float32Array, i: number, width = dim) =>
  data.subarray(i * width, (i + 1) * width);

/** Self first at 0, then distinct valid ids sorted by (distance, index). */
function expectConvention(knn: KnnLists, data: Float32Array, metric: UMAPMetric, width = dim) {
  let error = 0;
  let unsorted = 0;
  for (let i = 0; i < knn.nRows; i++) {
    const ids = knn.indices.subarray(i * knn.k, (i + 1) * knn.k);
    const d = knn.distances.subarray(i * knn.k, (i + 1) * knn.k);
    if (ids[0] !== i || d[0] !== 0 || new Set(ids).size !== knn.k) unsorted++;
    for (let j = 1; j < knn.k; j++) {
      if (!(ids[j] >= 0 && ids[j] < knn.nRows)) unsorted++;
      if (j > 1 && !(d[j - 1] < d[j] || (d[j - 1] === d[j] && ids[j - 1] < ids[j]))) unsorted++;
      const truth = metricDistance(at(data, i, width), at(data, ids[j], width), metric);
      error = Math.max(error, Math.abs(truth - d[j]));
    }
  }
  expect(unsorted).toBe(0);
  expect(error).toBeLessThan(2e-5);
}

async function recall(knn: KnnLists, data: Float32Array, metric: UMAPMetric): Promise<number> {
  const truth = await computeKnn({ train: data, n, dim, k, metric, backend: 'cpu' });
  let hits = 0;
  for (let i = 0; i < n; i++) {
    const found = new Set(knn.indices.subarray(i * knn.k, i * knn.k + k));
    for (let j = 1; j < k; j++) if (found.has(truth.indices[i * k + j])) hits++;
  }
  return hits / (n * (k - 1));
}

const quick = { seed: 3, init: 'random', nEpochs: 6, backend: 'cpu' } as const;

afterEach(() => vi.restoreAllMocks());

describe('refit options', () => {
  it('rejects invalid values without touching the model', async () => {
    const model = new UMAP(quick);
    await model.fit({ data: frame(0), dim });
    const before = model.embedding;
    const input = { data: frame(1), dim };
    const bad: [object, RegExp][] = [
      [{ neighbors: 'fast' }, /neighbors must be/],
      [{ refineRounds: 0 }, /refineRounds/],
      [{ refineRounds: 1.5 }, /refineRounds/],
      [{ init: 'spectral' }, /init must be 'previous'/],
    ];
    for (const [options, message] of bad) {
      await expect(model.initializeFit(input, options as RefitOptions)).rejects.toThrow(message);
      await expect(model.fit(input, options as RefitOptions)).rejects.toThrow(message);
    }
    expect(model.embedding).toBe(before);
  });

  const fallbacks: [string, UMAPOptions, () => { data: Float32Array; dim: number }][] = [
    ['another number of points', {}, () => ({ data: frame(1, n - 1), dim })],
    ['another number of dimensions', {}, () => ({ data: frame(1, n, dim + 1), dim: dim + 1 })],
    ['another metric', { metric: 'cosine' }, () => ({ data: frame(1), dim })],
    ['wider lists', { maxNeighbors: 25 }, () => ({ data: frame(1), dim })],
  ];
  it.each(fallbacks)(
    'searches when the previous lists do not fit: %s',
    async (_, changes, next) => {
      for (const neighbors of ['refine', 'reuse'] as const) {
        const model = new UMAP(quick);
        const fresh = new UMAP({ ...quick, ...changes });
        await model.initializeFit({ data: frame(0), dim });
        model.setParams(changes);
        await model.initializeFit(next(), { neighbors });
        await fresh.initializeFit(next());
        expect(model.activeKnnAlgorithm).toBe('exact');
        expect(lists(model)).toEqual(lists(fresh));
      }
    }
  );

  it('serves a first fit, also through fit() and after dispose()', async () => {
    const options = { neighbors: 'refine', init: 'previous' } as const;
    const input = { data: frame(0), dim };
    const expected = await new UMAP(quick).fit_transform(input);
    const model = new UMAP(quick);
    expect(await model.fit_transform(input, options)).toEqual(expected);
    expect(model.activeKnnAlgorithm).toBe('exact');
    model.dispose();
    await model.fit(input, options);
    expect(model.activeKnnAlgorithm).toBe('exact');
  });

  it('a plain call after a refinement searches as a new model does', async () => {
    const model = new UMAP(quick);
    await model.initializeFit({ data: frame(0), dim });
    await model.initializeFit({ data: frame(1), dim }, { neighbors: 'refine' });
    await model.initializeFit({ data: frame(2), dim });
    const fresh = new UMAP(quick);
    await fresh.initializeFit({ data: frame(2), dim });
    expect(model.activeKnnAlgorithm).toBe('exact');
    expect(lists(model)).toEqual(lists(fresh));
    expect(graph(model)).toEqual(graph(fresh));
  });

  it('keeps refined lists for layout and graph changes, not for a new search setting', async () => {
    const model = new UMAP(quick);
    await model.initializeFit({ data: frame(0), dim });
    await model.initializeFit({ data: frame(1), dim }, { neighbors: 'refine' });
    const refined = lists(model);
    model.setParams({ minDist: 0.4, nNeighbors: 9 });
    await model.step();
    expect(lists(model)).toBe(refined);
    for (const change of [{ seed: 9 }, { nNeighbors: 18 }, { knnAlgorithm: 'exact' }] as const) {
      await model.initializeFit({ data: frame(1), dim }, { neighbors: 'refine' });
      expect(model.activeKnnAlgorithm).toBe('refined');
      model.setParams(change);
      expect(model.isFinished).toBe(false);
      await model.step();
      expect(model.activeKnnAlgorithm).toBe('exact');
    }
  });

  it('handles data sets smaller than the refined width', async () => {
    for (const points of [2, 3, 5, 17, 21]) {
      const model = new UMAP({ ...quick, nEpochs: 0 });
      for (const [t, neighbors] of (['search', 'refine', 'reuse'] as const).entries()) {
        await model.initializeFit({ data: frame(t, points), dim }, { neighbors });
        expectConvention(lists(model), frame(t, points), 'euclidean');
      }
    }
  });

  it('completes the lists of closed groups with distinct points', async () => {
    // Groups of exactly nNeighbors points far apart: no path leaves a group.
    const groups = (t: number) => {
      const data = randomMatrix(300, dim, 20 + t);
      for (let i = 0; i < 300; i++) data[i * dim] += 100 * Math.floor(i / k);
      return data;
    };
    const model = new UMAP(quick);
    await model.initializeFit({ data: groups(0), dim });
    await model.initializeFit({ data: groups(1), dim }, { neighbors: 'refine', refineRounds: 3 });
    expect(lists(model).k).toBe(20);
    expectConvention(lists(model), groups(1), 'euclidean');
  });
});

describe("init: 'previous'", () => {
  it.each([
    ['a finished fit', async (model: UMAP) => void (await model.step(100))],
    ['a run in progress', async (model: UMAP) => void (await model.step(3))],
  ])('starts exactly from the embedding of %s', async (_, advance) => {
    const model = new UMAP(quick);
    await model.initializeFit({ data: frame(0), dim });
    await advance(model);
    const current = (await model.getEmbedding()).slice();
    // A pending init option gives way to the explicit request.
    model.setParams({ init: 'random' });
    await model.initializeFit({ data: frame(1), dim }, { init: 'previous' });
    expect(model.embedding).toEqual(current);
    expect(model.epoch).toBe(0);
    await model.step(2);
    model.setParams({ init: 'random' });
    const stepped = (await model.getEmbedding()).slice();
    await model.initializeFit(undefined, { init: 'previous' });
    expect(model.embedding).toEqual(stepped);
  });

  it('lets an array init place the first fit and the embedding the next ones', async () => {
    const init = Float32Array.from({ length: 2 * n }, (_, i) => Math.sin(i));
    const model = new UMAP({ ...quick, init });
    const plain = new UMAP({ ...quick, init });
    const options = { init: 'previous', neighbors: 'refine' } as const;
    await model.initializeFit({ data: frame(0), dim }, options);
    await plain.initializeFit({ data: frame(0), dim });
    expect(model.embedding).toEqual(plain.embedding);
    for (let t = 1; t < 3; t++) {
      await model.step(6);
      const current = model.embedding;
      await model.initializeFit({ data: frame(t), dim }, options);
      expect(model.embedding).toEqual(current);
    }
  });

  it('gives fit() the result of an explicit step loop', async () => {
    const run = async (viaFit: boolean) => {
      const model = new UMAP(quick);
      await model.fit({ data: frame(0), dim });
      const options = { init: 'previous', neighbors: 'refine' } as const;
      if (viaFit) return model.fit_transform({ data: frame(1), dim }, options);
      await model.initializeFit({ data: frame(1), dim }, options);
      while (!model.isFinished) await model.step(4);
      return model.embedding;
    };
    expect(await run(true)).toEqual(await run(false));
  });

  it('uses the init option when the shape differs', async () => {
    const start = Float32Array.from({ length: 2 * n }, (_, i) => Math.sin(i));
    const halved = frame(1, n / 2);
    const cases: [UMAPOptions, Float32Array][] = [
      [{ nComponents: 1, init: start.subarray(0, n) }, frame(1)],
      // As many values as the current embedding, for other points.
      [{ nComponents: 4, init: start }, halved],
      [{ init: start.subarray(0, n) }, halved],
    ];
    for (const [changes, data] of cases) {
      const model = new UMAP({ ...quick, nEpochs: 0 });
      await model.fit({ data: frame(0), dim });
      // Set through a new object: setParams checks init against the old data.
      const fresh = new UMAP({ ...quick, nEpochs: 0, ...changes });
      Object.assign(model, { _params: (fresh as unknown as { _params: object })._params });
      await model.initializeFit({ data, dim }, { init: 'previous' });
      await fresh.initializeFit({ data, dim });
      expect(model.embedding).toEqual(fresh.embedding);
    }
  });
});

for (const backend of ['cpu', 'gpu'] as const) {
  describe.skipIf(backend === 'gpu' && !gpu)(`${backend} refit`, () => {
    beforeAll(async () => {
      if (backend === 'gpu') await installWebGPU();
    });
    const opts = { ...quick, backend };

    it.each(METRICS)('refines %s neighbors along a chain of re-fits', async (metric) => {
      const model = new UMAP({ ...opts, metric, nEpochs: 0 });
      await model.initializeFit({ data: frame(0), dim });
      for (let t = 1; t <= 8; t++) {
        await model.initializeFit({ data: frame(t), dim }, { neighbors: 'refine' });
      }
      const knn = lists(model);
      expect(model.activeKnnAlgorithm).toBe('refined');
      expect(knn.backend).toBe(backend);
      expectConvention(knn, frame(8), metric);
      expect(await recall(knn, frame(8), metric)).toBeGreaterThan(0.97);
    });

    it.each(METRICS)('reuses %s neighbors at their new distances', async (metric) => {
      const model = new UMAP({ ...opts, metric, nEpochs: 0 });
      await model.initializeFit({ data: frame(0), dim });
      const before = lists(model);
      const next = frame(6);
      await model.initializeFit({ data: next, dim }, { neighbors: 'reuse' });
      const after = lists(model);
      expect(model.activeKnnAlgorithm).toBe('reused');
      expect(after.k).toBe(before.k);
      expectConvention(after, next, metric);
      const sorted = (x: KnnLists, i: number) => x.indices.slice(i * k, (i + 1) * k).sort();
      for (let i = 0; i < n; i++) expect(sorted(after, i)).toEqual(sorted(before, i));
      expect(after.indices).not.toEqual(before.indices);
    });

    it.each(['cosine', 'correlation'] as const)(
      'keeps zero-norm and opposite rows right under %s',
      async (metric) => {
        const make = (t: number) => {
          const data = frame(t);
          data.fill(0, 0, 18 * dim);
          // Two opposite bundles, so that lists reach distance 2.
          for (let i = 18; i < 40; i++) {
            for (let c = 0; c < dim; c++) data[i * dim + c] = (i % 2 ? 1 : -1) * (c % 2 ? 2 : -1);
          }
          return data.slice(0, 40 * dim);
        };
        const model = new UMAP({ ...opts, metric, nNeighbors: 25, nEpochs: 0 });
        await model.initializeFit({ data: make(0), dim });
        const searched = lists(model);
        for (const neighbors of ['reuse', 'refine'] as const) {
          await model.initializeFit({ data: make(1), dim }, { neighbors });
          expectConvention(lists(model), make(1), metric);
        }
        const { distances, k: width } = lists(model);
        expect(distances.subarray(20 * width, 21 * width)).toContain(2);
        expect(searched.k).toBe(25);
        const { rows, cols } = graph(model);
        for (let e = 0; e < rows.length; e++) {
          if (rows[e] >= 18 && cols[e] >= 18) expect(rows[e] % 2).toBe(cols[e] % 2);
        }
      }
    );

    it('repeats a seeded sequence of calls exactly and transforms with the new data', async () => {
      const run = async () => {
        const model = new UMAP({ ...opts, maxNeighbors: 18 });
        await model.fit({ data: frame(0), dim });
        for (let t = 1; t <= 3; t++) {
          await model.fit(
            { data: frame(t), dim },
            { neighbors: t === 2 ? 'reuse' : 'refine', refineRounds: t, init: 'previous' }
          );
        }
        return model;
      };
      const a = await run();
      const b = await run();
      expect(b.embedding).toEqual(a.embedding);
      expect(lists(b)).toEqual(lists(a));
      // The queries are training points: each one's own row is at distance 0.
      const queries = { data: frame(3).slice(0, 5 * dim), dim };
      vi.mocked(computeKnn).mockClear();
      const placed = await a.transform(queries);
      expect(vi.mocked(computeKnn).mock.calls[0][0].train).toEqual(frame(3));
      const found = await vi.mocked(computeKnn).mock.results[0].value;
      for (let i = 0; i < 5; i++) {
        expect(found.indices[i * k]).toBe(i);
        expect(found.distances[i * k]).toBe(0);
      }
      expect(placed.every(Number.isFinite)).toBe(true);
    });

    it('leaves the model as it was when a re-fit fails or is aborted', async () => {
      const refit = { neighbors: 'refine', init: 'previous' } as const;
      const model = new UMAP(opts);
      await model.initializeFit({ data: frame(0), dim });
      await model.step(2);
      const before = { ...(model as unknown as Stages) };
      const embedding = (await model.getEmbedding()).slice();

      const controller = new AbortController();
      const aborted = model.fit(
        { data: frame(1), dim },
        { ...refit, signal: controller.signal, onProgress: () => controller.abort() }
      );
      await expect(aborted).rejects.toMatchObject({ name: 'AbortError' });
      const during = new AbortController();
      vi.mocked(computeKnn).mockImplementationOnce(async (search) => {
        during.abort();
        return computeKnn(search);
      });
      await expect(
        model.fit({ data: frame(1), dim }, { ...refit, signal: during.signal })
      ).rejects.toMatchObject({ name: 'AbortError' });
      vi.mocked(computeKnn).mockRejectedValueOnce(new Error('search failed'));
      await expect(model.initializeFit({ data: frame(1), dim }, refit)).rejects.toThrow(
        'search failed'
      );

      const after = model as unknown as Stages;
      expect(after._knnStage).toBe(before._knnStage);
      expect(after._graphStage).toBe(before._graphStage);
      expect(await model.getEmbedding()).toEqual(embedding);
      expect(await model.step()).toBe(3);

      // The next re-fit is the one that would have run without the failures.
      const other = new UMAP(opts);
      await other.initializeFit({ data: frame(0), dim });
      await model.initializeFit({ data: frame(1), dim }, refit);
      await other.initializeFit({ data: frame(1), dim }, refit);
      expect(lists(model)).toEqual(lists(other));
    });

    it('finds neighbors that no path of the previous lists leads to', async () => {
      // Two groups far apart, which then merge.
      const data = frame(0);
      const apart = data.map((v, i) => (i < (n / 2) * dim && i % dim === 0 ? v + 1000 : v));
      const model = new UMAP({ ...opts, nEpochs: 0 });
      await model.initializeFit({ data: apart, dim });
      for (let t = 0; t < 8; t++) {
        await model.initializeFit({ data, dim }, { neighbors: 'refine' });
      }
      expect(await recall(lists(model), data, 'euclidean')).toBeGreaterThan(0.95);
    });

    if (backend === 'gpu') {
      it.each(['euclidean', 'manhattan'] as const)(
        'refines to the lists of the CPU, ties included (%s)',
        async (metric) => {
          // Integers: float32 sums are exact. 272 dimensions use the wide loops.
          for (const width of [6, 272]) {
            const start = await computeKnn({
              train: clusteredIntegers(n, width, 1),
              n,
              dim: width,
              k,
              metric,
              backend: 'cpu',
            });
            const search = {
              train: clusteredIntegers(n, width, 2),
              n,
              dim: width,
              k: 20,
              metric,
              seed: 4,
              start: { lists: start, rounds: 3 },
            };
            const a = await computeKnn({ ...search, backend: 'gpu' });
            const b = await computeKnn({ ...search, backend: 'cpu' });
            expect(a.indices).toEqual(b.indices);
            expect(a.distances).toEqual(b.distances);
          }
        }
      );

      it('splits refinement into short submits', async () => {
        const device = (await getGPUDevice())!;
        const width = 1024;
        const start = await computeKnn({ train: frame(0), n, dim, k: 40, backend: 'cpu' });
        const train = randomMatrix(n, width, 1);
        const submit = vi.spyOn(device.queue, 'submit');
        const dispatch = vi.spyOn(GPUComputePassEncoder.prototype, 'dispatchWorkgroups');
        await computeKnn({
          train,
          n,
          dim: width,
          k: 40,
          backend: 'gpu',
          start: { lists: start, rounds: 1 },
        });
        // Rows of 40² candidates × 256 vec4 terms: 1e8 allows 244, so 3 workgroups.
        const groups = dispatch.mock.calls.map((c) => c[0]);
        expect(groups).toEqual([15, ...Array(5).fill(3)]);
        expect(submit.mock.calls.length).toBeGreaterThanOrEqual(groups.length);
      });

      it("refines on the CPU under 'auto' when the GPU fails, and throws under 'gpu'", async () => {
        const start = await computeKnn({ train: frame(0), n, dim, k, backend: 'cpu' });
        const search = {
          train: frame(1),
          n,
          dim,
          k: 20,
          seed: 4,
          start: { lists: start, rounds: 1 },
        };
        const expected = await computeKnn({ ...search, backend: 'cpu' });
        const device = (await getGPUDevice())!;
        const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
        // Enough repeated columns for 'auto' to choose the GPU.
        const reps = 12;
        const wide = new Float32Array(n * dim * reps);
        for (let i = 0; i < n; i++) wide.set(at(search.train, i), i * dim * reps);
        vi.spyOn(device, 'createBuffer').mockImplementation(() => {
          throw new Error('no memory');
        });
        const result = await computeKnn({
          ...search,
          train: wide,
          dim: dim * reps,
          backend: 'auto',
        });
        expect(warn).toHaveBeenCalled();
        expect(result).toMatchObject({ backend: 'cpu', algorithm: 'refined' });
        expect(result.indices).toEqual(expected.indices);
        await expect(computeKnn({ ...search, backend: 'gpu' })).rejects.toThrow(/no memory/);
      });
    }
  });
}
