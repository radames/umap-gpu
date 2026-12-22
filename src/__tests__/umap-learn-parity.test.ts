/**
 * Parity with umap-learn 0.6.1 (default / compatibility pipeline).
 *
 * The fixture is produced by scripts/gen-fixtures.py, which runs umap-learn's
 * own functions on a small fixed dataset with exact k-NN. The same k-NN is fed
 * to the TS implementation here:
 *
 *   - deterministic stages (smooth_knn_dist, membership strengths, fuzzy set
 *     operations, pruning, make_epochs_per_sample, find_ab_params) must agree
 *     to float32 precision;
 *   - the spectral layout must agree up to eigenvector sign, within the
 *     eigensolver tolerance;
 *   - final embeddings cannot be compared coordinate-wise (different RNGs), so
 *     their trustworthiness is compared with umap-learn's.
 */

import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

import {
  computeFuzzySimplicialSet,
  computeMembershipStrengths,
  smoothKnnDist,
  type FuzzyGraph,
} from '../fuzzy-set';
import { computeEpochsPerSample, findAB, pruneGraph } from '../umap';
import { componentLayout, spectralInit, spectralLayout } from '../spectral-init';
import { computeKnn } from '../knn';
import { metricDistance, type UMAPMetric } from '../metric';
import { cpuSgd } from '../fallback/cpu-sgd';
import { makeRng } from '../rng';
import { exactKnn, knnPreservation, rowsOf, trustworthiness } from './test-helpers';

interface Coo {
  rows?: number[];
  cols?: number[];
  vals: number[];
}
interface Fixture {
  umapLearnVersion: string;
  nNeighbors: number;
  qualityNNeighbors: number;
  nEpochs: number;
  data: number[][];
  knnIndices: number[][];
  knnDistances: number[][];
  sigmas: number[];
  rhos: number[];
  sigmasLc2_5: number[];
  rhosLc2_5: number[];
  membershipVals: number[];
  graphs: Record<string, Coo>;
  prunedEdges: number;
  epochsPerSample: number[];
  graphComponents: number;
  spectralLayout: number[][];
  spectralLayoutTrustworthiness: number;
  spectralLarge: { data: number[][]; layout: number[][] };
  ab: Array<{ minDist: number; spread: number; a: number; b: number }>;
  quality: Array<{ seed: number; trustworthiness: number; knnPreservation: number }>;
  metrics: Record<
    'cosine' | 'correlation' | 'manhattan',
    {
      knnIndices: number[][];
      knnDistances: number[][];
      sigmas: number[];
      rhos: number[];
      graph: Required<Coo>;
    }
  >;
  degenerate: { data: number[][] } & Record<'cosine' | 'correlation' | 'manhattan', number[][]>;
  componentLayout: {
    labels: number[];
    cases: Record<UMAPMetric, { data: number[][]; layout: number[][] }>;
  };
}

const here = dirname(fileURLToPath(import.meta.url));
const fx: Fixture = JSON.parse(
  readFileSync(join(here, 'fixtures', 'umap-learn-parity.json'), 'utf8')
);
const n = fx.data.length;
const k = fx.nNeighbors;

/** Max |a - b| / max(|b|, floor) over two arrays, which must be equal length. */
function maxRelErr(a: ArrayLike<number>, b: ArrayLike<number>, floor = 1e-6): number {
  expect(a.length).toBe(b.length);
  let worst = 0;
  for (let i = 0; i < a.length; i++) {
    worst = Math.max(worst, Math.abs(a[i] - b[i]) / Math.max(Math.abs(b[i]), floor));
  }
  return worst;
}

/** Fixture graph `key`, using the union graph's sparsity pattern when omitted. */
function fixtureGraph(key: string): Required<Coo> {
  const g = fx.graphs[key];
  const base = fx.graphs['mix1.0_lc1.0'];
  return { rows: g.rows ?? base.rows!, cols: g.cols ?? base.cols!, vals: g.vals };
}

/**
 * Sigma is only defined to the bisection tolerance: the search stops once
 * |psum - log2(k)| < 1e-5, and numba (fastmath) may sum psum in a different
 * order, so the search can stop one step earlier or later. That moves sigma,
 * and the weights derived from it, by up to ~1e-5 relative.
 */
const SIGMA_TOL = 1e-4;

function expectGraphEqual(ts: FuzzyGraph, key: string, tol: number): void {
  const ref = fixtureGraph(key);
  expect(Array.from(ts.rows)).toEqual(ref.rows);
  expect(Array.from(ts.cols)).toEqual(ref.cols);
  expect(maxRelErr(ts.vals, ref.vals)).toBeLessThan(tol);
}

describe(`umap-learn ${fx.umapLearnVersion} parity: graph construction`, () => {
  it('fixture comes from umap-learn 0.6.1', () => {
    expect(fx.umapLearnVersion).toBe('0.6.1');
  });

  it('smooth_knn_dist: sigmas and rhos match', () => {
    const { sigmas, rhos } = smoothKnnDist(fx.knnDistances, k);
    expect(maxRelErr(rhos, fx.rhos)).toBeLessThan(1e-7);
    expect(maxRelErr(sigmas, fx.sigmas)).toBeLessThan(1e-6);
  });

  it('smooth_knn_dist with fractional local_connectivity = 2.5 matches', () => {
    const { sigmas, rhos } = smoothKnnDist(fx.knnDistances, k, 2.5);
    expect(maxRelErr(rhos, fx.rhosLc2_5)).toBeLessThan(1e-6);
    expect(maxRelErr(sigmas, fx.sigmasLc2_5)).toBeLessThan(SIGMA_TOL);
  });

  it('compute_membership_strengths: directed weights match (k-NN order)', () => {
    const { sigmas, rhos } = smoothKnnDist(fx.knnDistances, k);
    const m = computeMembershipStrengths(fx.knnIndices, fx.knnDistances, sigmas, rhos, false);
    expect(Array.from(m.rows)).toEqual(fx.knnIndices.flatMap((_, i) => Array(k).fill(i)));
    expect(Array.from(m.cols)).toEqual(fx.knnIndices.flat());
    expect(maxRelErr(m.vals, fx.membershipVals)).toBeLessThan(1e-6);
  });

  it.each([
    ['mix1.0_lc1.0', 1.0, 1.0, 1e-6],
    ['mix0.0_lc1.0', 0.0, 1.0, 1e-6],
    ['mix0.5_lc1.0', 0.5, 1.0, 1e-6],
    ['mix1.0_lc2.5', 1.0, 2.5, SIGMA_TOL],
  ])('fuzzy_simplicial_set %s: symmetrized graph matches', (key, mix, lc, tol) => {
    const g = computeFuzzySimplicialSet(fx.knnIndices, fx.knnDistances, k, mix, lc);
    expectGraphEqual(g, key, tol);
  });

  it('pruning + make_epochs_per_sample match simplicial_set_embedding', () => {
    const g = computeFuzzySimplicialSet(fx.knnIndices, fx.knnDistances, k);
    const pruned = pruneGraph(g, fx.nEpochs);
    expect(pruned.rows.length).toBe(fx.prunedEdges);
    const eps = computeEpochsPerSample(pruned.vals, fx.nEpochs);
    // numba's fastmath may compute w / max as w * (1 / max): one float32 ulp.
    expect(maxRelErr(eps, fx.epochsPerSample)).toBeLessThan(3e-7);
  });

  it.each(fx.ab.map((r) => [r.minDist, r.spread, r.a, r.b]))(
    'find_ab_params(minDist=%s, spread=%s) matches scipy curve_fit',
    (minDist, spread, a, b) => {
      const ours = findAB(minDist, spread);
      // scipy's own fit tolerance is ~1e-8 relative on the residual; the
      // parameters agree to ~1e-6.
      expect(Math.abs(ours.a - a) / a).toBeLessThan(1e-5);
      expect(Math.abs(ours.b - b) / b).toBeLessThan(1e-5);
    }
  );
});

/** Largest |ours - ±ref| over each column, with the best sign per column (and per component). */
function maxErrUpToSign(
  ours: Float64Array,
  ref: number[][],
  dim: number,
  groups: Int32Array
): number {
  let worst = 0;
  const nGroups = Math.max(...groups) + 1;
  for (let g = 0; g < nGroups; g++) {
    for (let d = 0; d < dim; d++) {
      let plus = 0;
      let minus = 0;
      for (let i = 0; i < ref.length; i++) {
        if (groups[i] !== g) continue;
        plus = Math.max(plus, Math.abs(ours[i * dim + d] - ref[i][d]));
        minus = Math.max(minus, Math.abs(ours[i * dim + d] + ref[i][d]));
      }
      worst = Math.max(worst, Math.min(plus, minus));
    }
  }
  return worst;
}

function columnScale(ref: number[][]): number {
  let m = 0;
  for (const r of ref) for (const v of r) m = Math.max(m, Math.abs(v));
  return m;
}

describe(`umap-learn ${fx.umapLearnVersion} parity: spectral layout`, () => {
  it('disconnected graph (2 components): multi_component_layout matches up to sign', async () => {
    const g = pruneGraph(computeFuzzySimplicialSet(fx.knnIndices, fx.knnDistances, k), fx.nEpochs);
    const ours = await spectralLayout(g, n, 2, makeRng(0), fx.data);
    // Component of each point: by the sign of the ±unit meta-layout offset in x.
    const groups = Int32Array.from(fx.spectralLayout, (r) => (r[0] > 0 ? 0 : 1));
    expect(new Set(groups).size).toBe(fx.graphComponents);
    // Subtract the meta offsets (identical in both) so sign flips of each
    // component's eigenvectors can be matched independently.
    const meta = (i: number): [number, number] => (groups[i] === 0 ? [1, 0] : [-1, 0]);
    const oursCentered = ours.map((v, idx) => v - meta(Math.floor(idx / 2))[idx % 2]);
    const refCentered = fx.spectralLayout.map((r, i) => [r[0] - meta(i)[0], r[1] - meta(i)[1]]);
    const err = maxErrUpToSign(oursCentered, refCentered, 2, groups);
    expect(err / columnScale(refCentered)).toBeLessThan(1e-3);
  });

  it('connected graph with n > 200 (iterative eigensolver) matches ARPACK up to sign', async () => {
    const { data, layout } = fx.spectralLarge;
    const knn = exactKnn(data, k);
    const g = computeFuzzySimplicialSet(knn.indices, knn.distances, k);
    const ours = await spectralLayout(g, data.length, 2, makeRng(0), data);
    const err = maxErrUpToSign(ours, layout, 2, new Int32Array(data.length));
    // ARPACK runs with tol = 1e-4; agree to a small fraction of the axis scale.
    expect(err / columnScale(layout)).toBeLessThan(1e-2);
  });
});

/** The fit() pipeline from a precomputed exact k-NN, on the CPU. */
async function cpuPipeline(
  data: number[][],
  nNeighbors: number,
  seed: number
): Promise<Float32Array> {
  const nEpochs = 500; // umap-learn's default for n <= 10,000
  const rng = makeRng(seed);
  const knn = exactKnn(data, nNeighbors);
  const graph = pruneGraph(
    computeFuzzySimplicialSet(knn.indices, knn.distances, nNeighbors),
    nEpochs
  );
  const emb = await spectralInit(graph, data.length, 2, rng, data);
  const { a, b } = findAB(0.1, 1.0);
  return cpuSgd(
    emb,
    graph,
    computeEpochsPerSample(graph.vals, nEpochs),
    data.length,
    2,
    nEpochs,
    { a, b },
    undefined,
    rng
  );
}

describe(`umap-learn ${fx.umapLearnVersion} parity: embedding quality (CPU)`, () => {
  it('trustworthiness and k-NN preservation are on par with umap-learn', async () => {
    const kq = fx.qualityNNeighbors;
    const ref = fx.quality;
    const refT = ref.reduce((s, q) => s + q.trustworthiness, 0) / ref.length;
    const refP = ref.reduce((s, q) => s + q.knnPreservation, 0) / ref.length;
    const ts: { t: number; p: number }[] = [];
    for (const q of ref) {
      const emb = rowsOf(await cpuPipeline(fx.data, kq, q.seed), 2);
      ts.push({ t: trustworthiness(fx.data, emb, kq), p: knnPreservation(fx.data, emb, kq) });
    }
    const tsT = ts.reduce((s, q) => s + q.t, 0) / ts.length;
    const tsP = ts.reduce((s, q) => s + q.p, 0) / ts.length;
    console.log(
      `quality (k=${kq}, ${ts.length} seeds): umap-learn T=${refT.toFixed(4)} P=${refP.toFixed(4)}; ` +
        `CPU T=${tsT.toFixed(4)} P=${tsP.toFixed(4)}`
    );
    expect(tsT).toBeGreaterThan(refT - 0.01);
    expect(tsP).toBeGreaterThan(refP - 0.03);
  });

  it('the trustworthiness() helper agrees with sklearn', () => {
    expect(trustworthiness(fx.data, fx.data, 5)).toBeCloseTo(1, 12);
    expect(trustworthiness(fx.data, fx.spectralLayout, fx.qualityNNeighbors)).toBeCloseTo(
      fx.spectralLayoutTrustworthiness,
      10
    );
  });
});

describe(`umap-learn ${fx.umapLearnVersion} parity: metrics`, () => {
  const metrics = ['cosine', 'correlation', 'manhattan'] as const;
  const dim = fx.data[0].length;
  const flat = Float32Array.from(fx.data.flat());

  /**
   * Cosine and correlation distances come from unit rows stored in float32:
   * about 1e-7 absolute error (umap-learn computes them in float32 too). The
   * Manhattan sum is float64 here, float32 in numba.
   */
  const DIST_TOL: Record<(typeof metrics)[number], { rel: number; floor: number }> = {
    cosine: { rel: 1e-5, floor: 1e-2 },
    correlation: { rel: 1e-5, floor: 1e-2 },
    manhattan: { rel: 1e-6, floor: 1 },
  };

  for (const metric of metrics) {
    describe(metric, () => {
      const ref = fx.metrics[metric];

      it("exact k-NN (CPU) matches the neighbors of umap-learn's distance matrix", async () => {
        const knn = await computeKnn({ train: flat, n, dim, k, backend: 'cpu', metric });
        expect(Array.from(knn.indices)).toEqual(ref.knnIndices.flat());
        const { rel, floor } = DIST_TOL[metric];
        expect(maxRelErr(knn.distances, ref.knnDistances.flat(), floor)).toBeLessThan(rel);
      });

      it('sigmas, rhos and the fuzzy graph match', async () => {
        const { sigmas, rhos } = smoothKnnDist(ref.knnDistances, k);
        expect(maxRelErr(rhos, ref.rhos)).toBeLessThan(1e-7);
        expect(maxRelErr(sigmas, ref.sigmas)).toBeLessThan(SIGMA_TOL);
        const fromFixture = computeFuzzySimplicialSet(ref.knnIndices, ref.knnDistances, k);
        expect(Array.from(fromFixture.rows)).toEqual(ref.graph.rows);
        expect(Array.from(fromFixture.cols)).toEqual(ref.graph.cols);
        expect(maxRelErr(fromFixture.vals, ref.graph.vals)).toBeLessThan(SIGMA_TOL);

        // From our own search: the distance error carries into the weights.
        const knn = await computeKnn({ train: flat, n, dim, k, backend: 'cpu', metric });
        const g = computeFuzzySimplicialSet(
          Array.from({ length: n }, (_, i) => knn.indices.subarray(i * k, (i + 1) * k)),
          rowsOf(knn.distances, k),
          k
        );
        expect(Array.from(g.rows)).toEqual(ref.graph.rows);
        expect(Array.from(g.cols)).toEqual(ref.graph.cols);
        expect(maxRelErr(g.vals, ref.graph.vals, 1e-3)).toBeLessThan(1e-3);
      });

      it('degenerate rows (zero norm, constant, parallel, opposite) match', () => {
        const { data } = fx.degenerate;
        for (let i = 0; i < data.length; i++) {
          for (let j = 0; j < data.length; j++) {
            const want = fx.degenerate[metric][i][j];
            expect(Math.abs(metricDistance(data[i], data[j], metric) - want)).toBeLessThan(1e-6);
          }
        }
      });
    });
  }

  it("degenerate rows: the k-NN search gives umap-learn's distances", async () => {
    const { data } = fx.degenerate;
    const m = data.length;
    for (const metric of metrics) {
      const knn = await computeKnn({
        train: Float32Array.from(data.flat()),
        n: m,
        dim: data[0].length,
        k: m,
        backend: 'cpu',
        metric,
      });
      for (let i = 0; i < m; i++) {
        for (let c = 0; c < m; c++) {
          const j = knn.indices[i * m + c];
          const want = fx.degenerate[metric][i][j];
          expect(Math.abs(knn.distances[i * m + c] - want)).toBeLessThan(1e-6);
        }
      }
    }
  });

  for (const metric of ['euclidean', ...metrics] as const) {
    it(`component_layout (${metric}) matches sklearn's SpectralEmbedding of the centroids`, async () => {
      const { data, layout } = fx.componentLayout.cases[metric];
      const labels = Int32Array.from(fx.componentLayout.labels);
      const ours = await componentLayout(data, layout.length, labels, 2, makeRng(0), metric);
      // umap-learn averages float32 rows in float32 (numpy mean), the port in
      // float64: the centroids differ by float32 rounding, which the angular
      // distances amplify to a few 1e-6.
      expect(maxRelErr(ours, layout.flat(), 1e-2)).toBeLessThan(1e-5);
    });
  }
});
