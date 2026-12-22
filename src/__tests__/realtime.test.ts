/**
 * Real-time API on the CPU path: stage cache and setParams() invalidation,
 * initializeFit()/step()/getEmbedding(), cancellation, warm start, init
 * validation and the backend option.
 *
 * The k-NN search (the real one: exact, on the CPU since no WebGPU is
 * installed here) and the fuzzy-set builder are wrapped in spies, so tests can
 * count how often each stage is recomputed.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

vi.mock('../knn', async (importOriginal) => {
  const mod = await importOriginal<typeof import('../knn')>();
  return { ...mod, computeKnn: vi.fn(mod.computeKnn) };
});

vi.mock('../fuzzy-set', async (importOriginal) => {
  const mod = await importOriginal<typeof import('../fuzzy-set')>();
  return {
    ...mod,
    computeFuzzyGraphFromKnn: vi.fn(mod.computeFuzzyGraphFromKnn),
    smoothTrainingKnn: vi.fn(mod.smoothTrainingKnn),
  };
});

import { UMAP } from '../umap';
import { computeKnn } from '../knn';
import {
  computeFuzzySimplicialSet,
  computeFuzzyGraphFromKnn,
  smoothTrainingKnn,
} from '../fuzzy-set';
import type { FuzzyGraph } from '../fuzzy-set';
import { exactKnn } from './test-helpers';

const knnMock = vi.mocked(computeKnn);
/** k of each training-set search (transform() searches pass `queries`). */
const searches = () => knnMock.mock.calls.filter((c) => !c[0].queries).map((c) => c[0].k);
const graphMock = vi.mocked(computeFuzzyGraphFromKnn);
const smoothMock = vi.mocked(smoothTrainingKnn);

const here = dirname(fileURLToPath(import.meta.url));
const fx: {
  data: number[][];
  nNeighbors: number;
  graphs: Record<string, { rows?: number[]; cols?: number[]; vals: number[] }>;
} = JSON.parse(readFileSync(join(here, 'fixtures', 'umap-learn-parity.json'), 'utf8'));
const data = fx.data;
const n = data.length;

/** Plain arrays, so toEqual() reports bit-level differences. */
const arr = (a: Float32Array | null) => Array.from(a ?? []);

/** Step a model to the end of its run, `chunk` epochs at a time. */
async function stepToEnd(umap: UMAP, chunk: number): Promise<void> {
  for (let guard = 0; !umap.isFinished && guard < 10_000; guard++) await umap.step(chunk);
}

/** Private stage records, for tests that check what the cache holds. */
function stages(umap: UMAP) {
  return umap as unknown as {
    _knnStage: { k: number } | null;
    _graphStage: { k: number; graph: FuzzyGraph } | null;
    _layoutStage: { initial: Float32Array } | null;
  };
}

beforeEach(() => {
  knnMock.mockClear();
  graphMock.mockClear();
  smoothMock.mockClear();
});

describe('step API', () => {
  it('a seeded initializeFit + step loop equals fit() exactly', async () => {
    const opts = { seed: 11, nNeighbors: 10, nEpochs: 120, backend: 'cpu' as const };
    const expected = await new UMAP(opts).fit_transform(data);

    for (const chunk of [1, 7, 50, 1000]) {
      const umap = new UMAP(opts);
      expect(await umap.initializeFit(data)).toBe(120);
      expect(umap.epoch).toBe(0);
      expect(umap.totalEpochs).toBe(120);
      expect(umap.isFinished).toBe(false);
      await stepToEnd(umap, chunk);
      expect(umap.epoch).toBe(120);
      expect(arr(await umap.getEmbedding())).toEqual(arr(expected));
      expect(arr(umap.embedding)).toEqual(arr(expected));
    }
  });

  it('step() returns the epochs completed and is a no-op once finished', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 30, backend: 'cpu' });
    await umap.initializeFit(data);
    expect(await umap.step()).toBe(1);
    expect(await umap.step(10)).toBe(11);
    expect(await umap.step(100)).toBe(30);
    expect(umap.isFinished).toBe(true);
    const done = umap.embedding;
    expect(await umap.step(5)).toBe(30);
    expect(umap.embedding).toBe(done);
  });

  it('initializeFit() exposes the initial embedding and getEmbedding() tracks the run', async () => {
    const umap = new UMAP({ seed: 2, nNeighbors: 10, nEpochs: 50, backend: 'cpu' });
    await umap.initializeFit(data);
    const initial = arr(umap.embedding);
    expect(initial).toHaveLength(n * 2);
    expect(arr(await umap.getEmbedding())).toEqual(initial);
    await umap.step(5);
    const after = await umap.getEmbedding();
    expect(arr(after)).not.toEqual(initial);
    expect(umap.embedding).toBe(after);
  });

  it('calls are serialized in order', async () => {
    const umap = new UMAP({ seed: 3, nNeighbors: 10, nEpochs: 40, backend: 'cpu' });
    const init = umap.initializeFit(data);
    const results = await Promise.all([init, umap.step(5), umap.step(5), umap.step(5)]);
    expect(results).toEqual([40, 5, 10, 15]);
  });

  it('step() and initializeFit() without data reject before a fit', async () => {
    const umap = new UMAP({ backend: 'cpu' });
    await expect(umap.step()).rejects.toThrow(/initializeFit\(\) or fit\(\)/);
    await expect(umap.initializeFit()).rejects.toThrow(/pass the data/);
    await expect(umap.getEmbedding()).rejects.toThrow(/initializeFit\(\) or fit\(\)/);
    await expect(umap.step(-1)).rejects.toThrow(/non-negative integer/);
  });
});

describe('stage cache and setParams()', () => {
  it('layout-only params re-run the layout without recomputing the k-NN or graph', async () => {
    const umap = new UMAP({ seed: 4, nNeighbors: 10, nEpochs: 60, backend: 'cpu' });
    await umap.fit(data);
    expect(knnMock).toHaveBeenCalledTimes(1);
    expect(graphMock).toHaveBeenCalledTimes(1);
    expect(umap.isFinished).toBe(true);

    for (const change of [
      { minDist: 0.5 },
      { spread: 2 },
      { repulsionStrength: 2 },
      { learningRate: 0.5 },
      { negativeSampleRate: 3 },
      { nEpochs: 80 },
    ]) {
      const before = umap.embedding;
      umap.setParams(change);
      expect(umap.isFinished).toBe(false);
      await stepToEnd(umap, 25);
      expect(umap.embedding).not.toBe(before);
    }
    expect(umap.totalEpochs).toBe(80);
    expect(knnMock).toHaveBeenCalledTimes(1);
    expect(graphMock).toHaveBeenCalledTimes(1);
  });

  it('graph params rebuild the graph but not the k-NN', async () => {
    const umap = new UMAP({
      seed: 5,
      nNeighbors: 10,
      maxNeighbors: 20,
      nEpochs: 30,
      backend: 'cpu',
    });
    await umap.fit(data);
    expect(searches()).toEqual([20]);

    for (const change of [
      { nNeighbors: 5 },
      { nNeighbors: 20 },
      { localConnectivity: 2 },
      { setOpMixRatio: 0.5 },
    ]) {
      umap.setParams(change);
      await stepToEnd(umap, 30);
    }
    expect(knnMock).toHaveBeenCalledTimes(1);
    expect(graphMock).toHaveBeenCalledTimes(5);
    expect(stages(umap)._graphStage!.k).toBe(20);
  });

  it('setOpMixRatio reuses the bandwidths and gives the graph of a fresh model', async () => {
    const opts = { seed: 5, nNeighbors: 10, maxNeighbors: 15, nEpochs: 5, backend: 'cpu' as const };
    for (const metric of ['euclidean', 'cosine'] as const) {
      smoothMock.mockClear();
      const umap = new UMAP({ ...opts, metric });
      await umap.fit(data);
      let changed = {};
      for (const [change, computed] of [
        [{ setOpMixRatio: 0.5 }, 1],
        [{ setOpMixRatio: 0 }, 1],
        [{ minDist: 0.3 }, 1],
        [{ localConnectivity: 2 }, 2],
        [{ nNeighbors: 7 }, 3],
        [{ setOpMixRatio: 0.25 }, 3],
        [{ nNeighbors: 15 }, 4],
      ] as const) {
        changed = { ...changed, ...change };
        umap.setParams(change);
        await umap.step(0);
        expect(smoothMock).toHaveBeenCalledTimes(computed);
      }
      const fresh = new UMAP({ ...opts, metric, ...changed });
      await fresh.initializeFit(data);
      expect(stages(umap)._graphStage!.graph).toEqual(stages(fresh)._graphStage!.graph);

      // New data: nothing is reused.
      smoothMock.mockClear();
      await umap.fit(data.map((r) => r.map((v) => v * 2 + 1)));
      expect(smoothMock).toHaveBeenCalledTimes(1);
    }
  });

  it('nNeighbors above the searched count recomputes the k-NN; backend does not', async () => {
    const umap = new UMAP({ seed: 6, nNeighbors: 10, nEpochs: 20, backend: 'cpu' });
    await umap.fit(data);
    umap.setParams({ nNeighbors: 12 });
    await stepToEnd(umap, 20);
    expect(searches()).toEqual([10, 12]);

    // The search is exact: its result does not depend on the backend.
    umap.setParams({ backend: 'auto' });
    await stepToEnd(umap, 20);
    expect(searches()).toEqual([10, 12]);
    expect(graphMock).toHaveBeenCalledTimes(2);
  });

  it('seed restarts the random stream without invalidating anything', async () => {
    const umap = new UMAP({ seed: 7, nNeighbors: 10, nEpochs: 20, backend: 'cpu' });
    await umap.fit(data);
    umap.setParams({ seed: 8 });
    expect(umap.isFinished).toBe(true);
  });

  it('computing more neighbors (maxNeighbors) and truncating gives the same fit', async () => {
    const opts = { seed: 9, nNeighbors: 10, nEpochs: 100, backend: 'cpu' as const };
    const direct = await new UMAP(opts).fit_transform(data);
    const wide = new UMAP({ ...opts, maxNeighbors: 25 });
    const truncated = await wide.fit_transform(data);
    expect(searches()).toEqual([10, 25]);
    expect(arr(truncated)).toEqual(arr(direct));
  });

  it('a graph from truncated neighbor lists matches the umap-learn fixture', async () => {
    const k = fx.nNeighbors;
    const umap = new UMAP({ nNeighbors: k, maxNeighbors: 3 * k, nEpochs: 0, backend: 'cpu' });
    await umap.fit(data);
    expect(stages(umap)._knnStage!.k).toBe(3 * k);
    const g = stages(umap)._graphStage!.graph;

    // Same as building the graph from a k-neighbor search directly (on the
    // float32 data, with float32 distances, as the model computes them)...
    const knn = exactKnn(
      data.map((r) => Float32Array.from(r)),
      k
    );
    const dists = knn.distances.map((r) => r.map(Math.fround));
    const direct = computeFuzzySimplicialSet(knn.indices, dists, k);
    expect(Array.from(g.rows)).toEqual(Array.from(direct.rows));
    expect(Array.from(g.cols)).toEqual(Array.from(direct.cols));
    expect(Array.from(g.vals)).toEqual(Array.from(direct.vals));

    // ...and the same graph umap-learn builds (to sigma's bisection tolerance).
    const ref = fx.graphs['mix1.0_lc1.0'];
    expect(Array.from(g.rows)).toEqual(ref.rows);
    expect(Array.from(g.cols)).toEqual(ref.cols);
    for (let e = 0; e < ref.vals.length; e++) {
      expect(Math.abs(g.vals[e] - ref.vals[e])).toBeLessThan(1e-4 * Math.max(ref.vals[e], 1e-6));
    }
  });

  it('setParams + reseed + spectral init equals a fresh fit with those params', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 15, nEpochs: 80, backend: 'cpu' });
    await umap.fit(data);
    umap.setParams({ nNeighbors: 10, minDist: 0.3, init: 'spectral', seed: 42 });
    await stepToEnd(umap, 13);

    const fresh = await new UMAP({
      seed: 42,
      nNeighbors: 10,
      minDist: 0.3,
      nEpochs: 80,
      backend: 'cpu',
    }).fit_transform(data);
    expect(arr(umap.embedding)).toEqual(arr(fresh));
  });

  it('a changed layout warm-starts from the current embedding', async () => {
    const umap = new UMAP({ seed: 3, nNeighbors: 10, nEpochs: 40, backend: 'cpu' });
    await umap.fit(data);
    const before = arr(umap.embedding);
    umap.setParams({ minDist: 0.8 });
    expect(await umap.step(0)).toBe(0);
    expect(arr(await umap.getEmbedding())).toEqual(before);

    // Also mid-run: the new run starts where the old one is.
    await umap.step(10);
    const mid = arr(await umap.getEmbedding());
    umap.setParams({ repulsionStrength: 0.5 });
    await umap.step(0);
    expect(umap.epoch).toBe(0);
    expect(arr(await umap.getEmbedding())).toEqual(mid);
  });

  it('initializeFit() without data restarts the run warm on the cached stages', async () => {
    const umap = new UMAP({ seed: 3, nNeighbors: 10, nEpochs: 40, backend: 'cpu' });
    await umap.fit(data);
    const before = arr(umap.embedding);
    expect(await umap.initializeFit()).toBe(40);
    expect(umap.epoch).toBe(0);
    expect(arr(await umap.getEmbedding())).toEqual(before);
    expect(knnMock).toHaveBeenCalledTimes(1);
    expect(graphMock).toHaveBeenCalledTimes(1);
  });

  it('nComponents changes restart from the init, not the old embedding', async () => {
    const umap = new UMAP({ seed: 3, nNeighbors: 10, nEpochs: 20, backend: 'cpu' });
    await umap.fit(data);
    umap.setParams({ nComponents: 3 });
    await stepToEnd(umap, 20);
    expect(umap.embedding).toHaveLength(n * 3);
    expect(await umap.transform(data.slice(0, 4))).toHaveLength(4 * 3);
    expect(searches()).toHaveLength(1);
  });

  it('invalid setParams() throws and changes nothing', async () => {
    const umap = new UMAP({ seed: 3, nNeighbors: 10, nEpochs: 20, backend: 'cpu' });
    await umap.fit(data);
    expect(() => umap.setParams({ minDist: 5, spread: 1 })).toThrow(/minDist/);
    expect(() => umap.setParams({ nNeighbors: 1 })).toThrow(/nNeighbors/);
    expect(() => umap.setParams({ backend: 'tpu' as never })).toThrow(/backend/);
    expect(umap.isFinished).toBe(true);
  });

  it('undefined resets an option to its default', async () => {
    const umap = new UMAP({ seed: 3, nNeighbors: 10, minDist: 0.5, nEpochs: 20, backend: 'cpu' });
    await umap.fit(data);
    umap.setParams({ minDist: undefined });
    expect(umap.isFinished).toBe(false);
    umap.setParams({ minDist: 0.5 });
    expect(umap.isFinished).toBe(true);
  });
});

describe('transform() alongside other calls', () => {
  const opts = { seed: 21, nNeighbors: 10, nEpochs: 60, backend: 'cpu' as const };
  const some = data.slice(0, 40);
  const others = data.slice(40, 70).map((r) => r.map((v) => v + 0.1));

  /** Make every clock read 20 ms later than the last, so each epoch yields. */
  function slowClock() {
    let t = 0;
    return vi.spyOn(performance, 'now').mockImplementation(() => (t += 20));
  }

  it('yields between epochs without changing the result', async () => {
    const expected = await (await new UMAP(opts).fit(data)).transform(some);
    const umap = await new UMAP(opts).fit(data);
    const clock = slowClock();
    const timers = vi.spyOn(globalThis, 'setTimeout');
    try {
      expect(arr(await umap.transform(some))).toEqual(arr(expected));
      expect(timers.mock.calls.length).toBeGreaterThanOrEqual(opts.nEpochs / 3);
    } finally {
      timers.mockRestore();
      clock.mockRestore();
    }
  });

  it('concurrent seeded calls give the results of sequential ones', async () => {
    const start = async () => {
      const umap = new UMAP(opts);
      await umap.initializeFit(data);
      return umap;
    };
    const calls: ((umap: UMAP) => Promise<Float32Array | number>)[] = [
      (u) => u.step(20),
      (u) => u.getEmbedding(),
      (u) => u.transform(some),
      (u) => u.step(15),
      (u) => u.transform(others),
      (u) => u.transform(some, true),
      (u) => u.step(100),
      (u) => u.transform(others),
    ];
    const plain = (r: Float32Array | number) => (typeof r === 'number' ? r : arr(r));

    const sequential = await start();
    const expected = [];
    for (const call of calls) expected.push(plain(await call(sequential)));

    const concurrent = await start();
    const clock = slowClock();
    try {
      const results = await Promise.all(calls.map((call) => call(concurrent)));
      expect(results.map(plain)).toEqual(expected);
    } finally {
      clock.mockRestore();
    }
    expect(arr(concurrent.embedding)).toEqual(arr(sequential.embedding));
  });

  it('called from a progress callback, runs once the fit is done', async () => {
    const expected = await (await new UMAP(opts).fit(data)).transform(some);
    const umap = new UMAP(opts);
    let inner: Promise<Float32Array> | undefined;
    await umap.fit(data, () => {
      inner ??= umap.transform(some);
    });
    expect(arr(await inner!)).toEqual(arr(expected));
  });

  it('copies its input when called, and a failed call does not block the next', async () => {
    const dim = data[0].length;
    const flat = Float32Array.from(some.flat());
    const expected = await (await new UMAP(opts).fit(data)).transform(some);
    const umap = await new UMAP(opts).fit(data);
    const failed = umap.transform([[1, 2]]);
    const pending = umap.transform({ data: flat, dim });
    flat.fill(0);
    await expect(failed).rejects.toThrow(/fitted on/);
    expect(arr(await pending)).toEqual(arr(expected));
  });
});

describe('cancellation', () => {
  it('aborting stops within one epoch and leaves the previous model in place', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 200, backend: 'cpu' });
    await umap.fit(data);
    const before = umap.embedding;
    const kept = stages(umap)._knnStage;

    const controller = new AbortController();
    const seen: number[] = [];
    const run = umap.fit(
      data.map((r) => r.map((v) => v * 2)),
      {
        signal: controller.signal,
        onProgress: (epoch) => {
          seen.push(epoch);
          if (epoch === 9) controller.abort();
        },
      }
    );
    await expect(run).rejects.toMatchObject({ name: 'AbortError' });
    expect(seen.at(-1)).toBe(9);

    // The previous model is untouched.
    expect(searches()).toHaveLength(2);
    expect(stages(umap)._knnStage).toBe(kept);
    expect(umap.embedding).toBe(before);
    expect(umap.isFinished).toBe(true);
    await expect(umap.transform(data.slice(0, 3))).resolves.toHaveLength(3 * 2);
  });

  it('an already-aborted signal rejects with its reason before doing any work', async () => {
    const umap = new UMAP({ backend: 'cpu', nNeighbors: 10 });
    const reason = new Error('stop');
    await expect(umap.fit(data, { signal: AbortSignal.abort(reason) })).rejects.toBe(reason);
    expect(knnMock).not.toHaveBeenCalled();
    expect(umap.embedding).toBeNull();
  });

  it('a progress callback returning false stops early and keeps the partial result', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 200, backend: 'cpu' });
    const seen: number[] = [];
    const result = await umap.fit_transform(data, (epoch) => {
      seen.push(epoch);
      return epoch < 20;
    });
    expect(seen).toHaveLength(21);
    expect(umap.epoch).toBe(21);
    expect(umap.isFinished).toBe(true);
    expect(result).toBe(umap.embedding);
    expect(result).toHaveLength(n * 2);
    expect(result.every(Number.isFinite)).toBe(true);

    // Same as stepping 21 epochs of the same run.
    const stepped = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 200, backend: 'cpu' });
    await stepped.initializeFit(data);
    await stepped.step(21);
    expect(arr(await stepped.getEmbedding())).toEqual(arr(result));
  });
});

describe('init option', () => {
  /** umap-learn's per-axis rescale of an initialisation into [0, 10]. */
  function rescaled(init: Float32Array, dim: number): number[] {
    const out = Float32Array.from(init);
    for (let d = 0; d < dim; d++) {
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = d; i < out.length; i += dim) {
        lo = Math.min(lo, out[i]);
        hi = Math.max(hi, out[i]);
      }
      for (let i = d; i < out.length; i += dim) out[i] = (10 * (out[i] - lo)) / (hi - lo);
    }
    return Array.from(out);
  }

  const given = Float32Array.from({ length: n * 2 }, (_, i) => Math.sin(i * 0.37) * 3 + (i % 2));

  it('starts from a given array, rescaled into [0, 10] like umap-learn', async () => {
    const umap = new UMAP({ init: given, nNeighbors: 10, nEpochs: 0, backend: 'cpu' });
    expect(arr(await umap.fit_transform(data))).toEqual(rescaled(given, 2));

    const stepped = new UMAP({ init: given, seed: 1, nNeighbors: 10, nEpochs: 30, backend: 'cpu' });
    await stepped.initializeFit(data);
    expect(arr(stepped.embedding)).toEqual(rescaled(given, 2));
    await stepToEnd(stepped, 30);
    const fitted = await new UMAP({
      init: given,
      seed: 1,
      nNeighbors: 10,
      nEpochs: 30,
      backend: 'cpu',
    }).fit_transform(data);
    expect(arr(stepped.embedding)).toEqual(arr(fitted));
  });

  it('setParams({ init }) makes the next layout start from it instead of warm-starting', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 20, backend: 'cpu' });
    await umap.fit(data);
    umap.setParams({ init: given });
    await umap.step(0);
    expect(arr(await umap.getEmbedding())).toEqual(rescaled(given, 2));
    // After that run starts, later changes warm-start again.
    await umap.step(5);
    const mid = arr(await umap.getEmbedding());
    umap.setParams({ minDist: 0.4 });
    await umap.step(0);
    expect(arr(await umap.getEmbedding())).toEqual(mid);
  });

  it("'random' is uniform in [0, 10] per axis and seeded", async () => {
    const a = new UMAP({ init: 'random', seed: 5, nNeighbors: 10, nEpochs: 0, backend: 'cpu' });
    const b = new UMAP({ init: 'random', seed: 5, nNeighbors: 10, nEpochs: 0, backend: 'cpu' });
    const ea = await a.fit_transform(data);
    expect(arr(ea)).toEqual(arr(await b.fit_transform(data)));
    for (let d = 0; d < 2; d++) {
      const axis = arr(ea).filter((_, i) => i % 2 === d);
      expect(Math.min(...axis)).toBe(0);
      expect(Math.max(...axis)).toBe(10);
    }
  });

  it('validates the init value and shape', async () => {
    expect(() => new UMAP({ init: 'pca' as never })).toThrow(/init must be/);
    expect(() => new UMAP({ init: [1, 2] as never })).toThrow(/init must be/);
    expect(() => new UMAP({ init: Float32Array.of(1, NaN) })).toThrow(
      /non-finite value at index 1/
    );
    expect(() => new UMAP({ init: Float32Array.of(1, Infinity) })).toThrow(/non-finite/);

    const wrong = new UMAP({ init: new Float32Array(n * 3), nNeighbors: 10, backend: 'cpu' });
    await expect(wrong.fit(data)).rejects.toThrow(/expected n \* nComponents = 150 \* 2 = 300/);
    expect(wrong.embedding).toBeNull();
    // The failed fit kept nothing.
    expect(stages(wrong)._knnStage).toBeNull();

    const fitted = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 10, backend: 'cpu' });
    await fitted.fit(data);
    expect(() => fitted.setParams({ init: new Float32Array(7) })).toThrow(/init has 7 values/);
    expect(fitted.isFinished).toBe(true);
  });
});

describe('backend option', () => {
  it("'cpu' and 'auto' without WebGPU run on the CPU", async () => {
    for (const backend of ['cpu', 'auto'] as const) {
      const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 10, backend });
      expect(umap.activeBackend).toBeNull();
      await umap.fit(data);
      expect(umap.activeBackend).toBe('cpu');
    }
  });

  it("'gpu' without WebGPU rejects and keeps the previous model", async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 10, backend: 'cpu' });
    await umap.fit(data);
    const before = umap.embedding;
    umap.setParams({ backend: 'gpu' });
    await expect(umap.step()).rejects.toThrow(/backend 'gpu' was requested but WebGPU failed/);
    expect(umap.embedding).toBe(before);

    const gpuOnly = new UMAP({ nNeighbors: 10, backend: 'gpu' });
    await expect(gpuOnly.fit(data)).rejects.toThrow(/navigator\.gpu is missing/);
    expect(gpuOnly.embedding).toBeNull();
  });

  it('rejects unknown backends and bad maxNeighbors', () => {
    expect(() => new UMAP({ backend: 'webgl' as never })).toThrow(/backend must be/);
    expect(() => new UMAP({ maxNeighbors: 1 })).toThrow(/maxNeighbors must be an integer >= 2/);
    expect(() => new UMAP({ maxNeighbors: 2.5 })).toThrow(/maxNeighbors/);
  });
});

describe('dispose()', () => {
  it('keeps the embedding but requires a new fit before transform or step', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 50, backend: 'cpu' });
    await umap.initializeFit(data);
    await umap.step(5);
    const at = await umap.getEmbedding();
    umap.dispose();
    expect(umap.embedding).toBe(at);
    expect(stages(umap)._knnStage).toBeNull();
    await expect(umap.transform(data.slice(0, 2))).rejects.toThrow(/disposed/);
    await expect(umap.step()).rejects.toThrow(/initializeFit\(\) or fit\(\)/);
    await umap.fit(data);
    await expect(umap.transform(data.slice(0, 2))).resolves.toHaveLength(4);
  });

  it('makes the calls before it reject and leaves nothing they computed', async () => {
    const calls: ((umap: UMAP) => Promise<unknown>)[] = [
      (umap) => umap.fit(data),
      (umap) => umap.fit_transform(data),
      (umap) => umap.initializeFit(data),
      (umap) => umap.initializeFit(),
      (umap) => umap.setParams({ minDist: 0.5 }).step(),
    ];
    for (const call of calls) {
      for (const wait of [0, 1, 4]) {
        const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 50, backend: 'cpu' });
        await umap.fit(data);
        const { embedding } = umap;
        const running = expect(call(umap)).rejects.toThrow(/dispose|initializeFit/);
        for (let i = 0; i < wait; i++) await Promise.resolve();
        umap.dispose();
        const next = umap.initializeFit(data);
        await running;
        expect(umap.embedding).toBe(embedding);
        // A call made after dispose() is not affected.
        expect(await next).toBe(50);
        expect(await umap.step(5)).toBe(5);
      }
    }
  });

  it('stops a fit in progress', async () => {
    const umap = new UMAP({ seed: 1, nNeighbors: 10, nEpochs: 50, backend: 'cpu' });
    const epochs: number[] = [];
    const running = umap.fit(data, (epoch) => {
      epochs.push(epoch);
      if (epoch === 4) umap.dispose();
    });
    await expect(running).rejects.toThrow(/dispose/);
    expect(epochs).toEqual([0, 1, 2, 3, 4]);
    expect(stages(umap)._knnStage).toBeNull();
    expect(umap.embedding).toBeNull();
  });
});
