/**
 * The `metric` option of the UMAP class on the CPU path: validation, stage
 * invalidation, transform() and embedding quality. The k-NN search (real,
 * exact, on the CPU since no WebGPU is installed here) is wrapped in a spy.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';

vi.mock('../knn', async (importOriginal) => {
  const mod = await importOriginal<typeof import('../knn')>();
  return { ...mod, computeKnn: vi.fn(mod.computeKnn) };
});

import { UMAP, fit } from '../umap';
import { computeKnn } from '../knn';
import { METRICS, type UMAPMetric } from '../metric';
import { makeRng } from '../rng';

const knnMock = vi.mocked(computeKnn);
/** Metric of each training-set search (transform() searches pass `queries`). */
const searches = () => knnMock.mock.calls.filter((c) => !c[0].queries).map((c) => c[0].metric);
const transformSearches = () =>
  knnMock.mock.calls.filter((c) => c[0].queries).map((c) => c[0].metric);

/**
 * Three clusters that differ only in direction, like word counts of three
 * topics in documents of very different lengths: a shared positive profile
 * (1 in every coordinate) plus 0.5 in the cluster's own coordinate, plus
 * noise, times a length spread log-uniformly over [0.1, 10]. In Euclidean
 * distance a vector's length outweighs its direction, so neighborhoods mix
 * the clusters; angular distances ignore the length.
 */
function directionClusters(perCluster: number, dim: number, seed: number) {
  const rng = makeRng(seed);
  const data: number[][] = [];
  const labels: number[] = [];
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < perCluster; i++) {
      const length = 10 ** (2 * rng() - 1);
      const row = Array.from({ length: dim }, () => 1 + 0.3 * (rng() - 0.5));
      row[c] += 0.5;
      data.push(row.map((v) => v * length));
      labels.push(c);
    }
  }
  return { data, labels };
}

/** Fraction of each point's k nearest points in `emb` that share its label. */
function labelPurity(emb: Float32Array, labels: number[], k: number): number {
  const n = labels.length;
  let same = 0;
  for (let i = 0; i < n; i++) {
    const d: Array<[number, number]> = [];
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      d.push([(emb[2 * i] - emb[2 * j]) ** 2 + (emb[2 * i + 1] - emb[2 * j + 1]) ** 2, j]);
    }
    d.sort((a, b) => a[0] - b[0]);
    for (let c = 0; c < k; c++) if (labels[d[c][1]] === labels[i]) same++;
  }
  return same / (n * k);
}

const { data, labels } = directionClusters(60, 10, 1);

beforeEach(() => {
  knnMock.mockClear();
});

describe('metric option', () => {
  it('defaults to euclidean and accepts each metric', async () => {
    await new UMAP({ seed: 1, nNeighbors: 8, nEpochs: 5, backend: 'cpu' }).fit(data);
    for (const metric of METRICS) {
      await new UMAP({ seed: 1, nNeighbors: 8, nEpochs: 5, backend: 'cpu', metric }).fit(data);
    }
    expect(searches()).toEqual(['euclidean', ...METRICS]);
  });

  it('rejects an unknown metric in the constructor, setParams() and fit()', async () => {
    const message = /metric must be 'euclidean', 'cosine', 'correlation' or 'manhattan', got l2/;
    expect(() => new UMAP({ metric: 'l2' as never })).toThrow(message);
    await expect(fit(data, { metric: 'l2' as never })).rejects.toThrow(message);

    const umap = new UMAP({ seed: 3, nNeighbors: 8, nEpochs: 10, backend: 'cpu' });
    await umap.fit(data);
    expect(() => umap.setParams({ metric: 'l2' as never })).toThrow(message);
    expect(umap.isFinished).toBe(true);
    await umap.step(5);
    expect(knnMock).toHaveBeenCalledTimes(1);
  });

  it('a metric change rebuilds the k-NN, graph and layout; other params do not search again', async () => {
    const umap = new UMAP({ seed: 5, nNeighbors: 10, nEpochs: 30, backend: 'cpu' });
    await umap.fit(data);
    const before = umap.embedding;

    umap.setParams({ metric: 'cosine' });
    expect(umap.isFinished).toBe(false);
    for (let guard = 0; !umap.isFinished && guard < 100; guard++) await umap.step(10);
    expect(searches()).toEqual(['euclidean', 'cosine']);
    expect(umap.embedding).not.toEqual(before);

    for (const change of [{ nNeighbors: 6 }, { minDist: 0.4 }, { localConnectivity: 2 }]) {
      umap.setParams(change);
      for (let guard = 0; !umap.isFinished && guard < 100; guard++) await umap.step(10);
    }
    expect(searches()).toEqual(['euclidean', 'cosine']);

    // Back to the default: searched again, and the same metric as given.
    umap.setParams({ metric: undefined });
    await umap.step(1);
    expect(searches()).toEqual(['euclidean', 'cosine', 'euclidean']);
  });

  it.each(METRICS)('%s: a seeded fit() equals a seeded step() loop', async (metric) => {
    const opts = { seed: 11, nNeighbors: 10, nEpochs: 40, backend: 'cpu' as const, metric };
    const direct = await new UMAP(opts).fit_transform(data);
    const stepped = new UMAP(opts);
    await stepped.initializeFit(data);
    while (!stepped.isFinished) await stepped.step(7);
    expect(Array.from((await stepped.getEmbedding())!)).toEqual(Array.from(direct));
  });

  it.each(METRICS)('%s: transform() searches with the fitted metric', async (metric) => {
    const umap = new UMAP({ seed: 2, nNeighbors: 10, nEpochs: 60, backend: 'cpu', metric });
    const emb = await umap.fit_transform(data);
    // A pending change of metric does not change the fitted model.
    const other: UMAPMetric = metric === 'manhattan' ? 'cosine' : 'manhattan';
    umap.setParams({ metric: other });
    const out = await umap.transform(data.slice(0, 5));
    expect(out).toHaveLength(10);
    expect(transformSearches()).toEqual([metric]);
    expect(Array.from(out).every(Number.isFinite)).toBe(true);
    // Training points land close to where they were embedded.
    let span = 0;
    for (const v of emb) span = Math.max(span, Math.abs(v));
    for (let i = 0; i < 5; i++) {
      const d = Math.hypot(out[2 * i] - emb[2 * i], out[2 * i + 1] - emb[2 * i + 1]);
      expect(d).toBeLessThan(0.2 * span);
    }
  });

  it('cosine: a scaled copy of a training point is placed with it', async () => {
    const umap = new UMAP({
      seed: 4,
      nNeighbors: 10,
      nEpochs: 80,
      backend: 'cpu',
      metric: 'cosine',
    });
    const emb = await umap.fit_transform(data);
    // Rows 0 and 100 scaled 3×: the same direction, so the same neighbors.
    const out = await umap.transform([data[0].map((v) => 3 * v), data[100].map((v) => 3 * v)]);
    const purity = (q: number, row: number) => {
      let best = Infinity;
      let label = -1;
      for (let j = 0; j < labels.length; j++) {
        const d = Math.hypot(out[2 * q] - emb[2 * j], out[2 * q + 1] - emb[2 * j + 1]);
        if (d < best) [best, label] = [d, labels[j]];
      }
      return label === labels[row];
    };
    expect(purity(0, 0)).toBe(true);
    expect(purity(1, 100)).toBe(true);
  });
});

describe('metric quality', () => {
  it('cosine and correlation separate clusters that differ in direction, not magnitude', async () => {
    const purity: Partial<Record<UMAPMetric, number>> = {};
    for (const metric of ['euclidean', 'cosine', 'correlation'] as const) {
      const emb = await fit(data, {
        seed: 3,
        nNeighbors: 15,
        nEpochs: 200,
        backend: 'cpu',
        metric,
      });
      purity[metric] = labelPurity(emb, labels, 10);
    }
    // Measured: 1.000, 1.000 and 0.457.
    expect(purity.cosine).toBeGreaterThan(0.97);
    expect(purity.correlation).toBeGreaterThan(0.97);
    expect(purity.euclidean).toBeLessThan(0.7);
  });
});

describe('angular disconnection distance', () => {
  it.each(['cosine', 'correlation'] as const)(
    '%s excludes exactly opposite vectors from fit and transform',
    async (metric) => {
      const model = new UMAP({
        metric,
        seed: 7,
        init: 'random',
        backend: 'cpu',
        nNeighbors: 3,
        nEpochs: 0,
      });
      const x = [1, -1];
      const opposite = [-1, 1];
      await model.fit([x, x, x, opposite]);
      const graph = (model as unknown as { _graphStage: { graph: { cols: Uint32Array } } })
        ._graphStage.graph;
      expect(graph.cols).not.toContain(3);
      const embedding = await model.fit_transform([x, x, x, x]);
      const projected = await model.transform([opposite, x, opposite]);
      for (let d = 0; d < 2; d++) {
        const centre = (embedding[d] + embedding[d + 2] + embedding[d + 4] + embedding[d + 6]) / 4;
        expect(projected[d]).toBeCloseTo(centre, 5);
        expect(projected[2 + d]).toBe(embedding[d]);
        expect(projected[4 + d]).toBeCloseTo(centre, 5);
      }
    }
  );
});
