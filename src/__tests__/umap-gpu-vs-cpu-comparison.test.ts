/**
 * Cross-implementation comparison tests for WebGPU vs CPU fallback.
 *
 * Both implementations run on *identical* inputs (same kNN graph, same
 * deterministic initial embedding, same hyperparameters) and their outputs
 * are compared using topology-based metrics that are invariant to rotation,
 * reflection, and translation.
 *
 * Both follow umap-learn's sampling and learning-rate schedule, but they do
 * not run the same update: the CPU path is umap-learn's sequential per-edge
 * SGD, while the GPU computes every step of an epoch from the positions at
 * the start of that epoch and applies their sum (Jacobi-style). The two also
 * draw *different* negative samples (the CPU consumes the RNG stream directly;
 * the GPU derives per-edge xorshift seeds from it). Both are seeded from the
 * same fixed RNG so the comparison is deterministic run-to-run. The tests
 * assert *structural* equivalence:
 *
 *   1. Both embeddings separate the two clusters.
 *   2. The within-cluster distance rank order agrees (Spearman r > 0.8).
 *   3. The 5-NN recall between the two embeddings exceeds 80 %.
 *   4. Both agree on the cluster label of every point's nearest neighbour.
 *   5. On the umap-learn parity dataset, the GPU embedding's trustworthiness
 *      is close to umap-learn's.
 *
 * Tests are skipped automatically when WebGPU is unavailable.
 */

import { describe, it, expect, beforeAll } from 'vitest';
import { vi } from 'vitest';

vi.mock('../hnsw-knn', () => ({
  computeKNN: vi.fn(),
  computeKNNWithIndex: vi.fn(),
}));

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

import { computeFuzzySimplicialSet } from '../fuzzy-set';
import { computeEpochsPerSample, findAB, pruneGraph } from '../umap';
import { spectralInit } from '../spectral-init';
import { cpuSgd } from '../fallback/cpu-sgd';
import { GPUSgd } from '../gpu/sgd';
import { makeRng } from '../rng';
import { exactKnn, knnPreservation, rowsOf, trustworthiness } from './test-helpers';

// ─── WebGPU availability ──────────────────────────────────────────────────────

const webGPUAvailable: boolean = (globalThis as Record<string, unknown>).__webGPUAvailable === true;

// ─── Helpers ──────────────────────────────────────────────────────────────────

/**
 * Two deterministic clusters, well-separated in `dim`-dimensional space.
 * Using sin/cos of the point index avoids RNG while keeping points non-collinear.
 */
function makeTwoClusters(
  nPerCluster = 12,
  dim = 6,
  center = 20
): { vectors: number[][]; labels: number[] } {
  const vectors: number[][] = [];
  const labels: number[] = [];

  for (let i = 0; i < nPerCluster; i++) {
    vectors.push(Array.from({ length: dim }, (_, d) => Math.sin(i * 1.1 + d * 0.7) * 0.4));
    labels.push(0);
  }
  for (let i = 0; i < nPerCluster; i++) {
    vectors.push(Array.from({ length: dim }, (_, d) => center + Math.sin(i * 1.1 + d * 0.7) * 0.4));
    labels.push(1);
  }

  return { vectors, labels };
}

/** Euclidean distance between two 2-D points stored in a flat Float32Array. */
function dist2D(emb: Float32Array, i: number, j: number): number {
  const dx = emb[i * 2] - emb[j * 2];
  const dy = emb[i * 2 + 1] - emb[j * 2 + 1];
  return Math.sqrt(dx * dx + dy * dy);
}

/**
 * Pairwise distances (i < j) between points of the same cluster. Distances
 * *between* clusters are left out: their rank order depends on how each
 * cluster ends up oriented relative to the other, which UMAP does not fix.
 */
function withinClusterDistances(emb: Float32Array, labels: number[]): number[] {
  const dists: number[] = [];
  for (let i = 0; i < labels.length; i++) {
    for (let j = i + 1; j < labels.length; j++) {
      if (labels[i] === labels[j]) dists.push(dist2D(emb, i, j));
    }
  }
  return dists;
}

/**
 * Spearman rank correlation of two equal-length arrays.
 * Returns a value in [-1, 1]; close to +1 means the orderings agree.
 */
function spearmanCorrelation(a: number[], b: number[]): number {
  const n = a.length;
  const ra = fractionalRanks(a);
  const rb = fractionalRanks(b);
  const mean = (n + 1) / 2;
  let num = 0,
    ssA = 0,
    ssB = 0;
  for (let i = 0; i < n; i++) {
    const da = ra[i] - mean;
    const db = rb[i] - mean;
    num += da * db;
    ssA += da * da;
    ssB += db * db;
  }
  return ssA === 0 || ssB === 0 ? 0 : num / Math.sqrt(ssA * ssB);
}

/** Assign 1-indexed fractional (average) ranks to handle ties. */
function fractionalRanks(arr: number[]): number[] {
  const sorted = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const r = new Array<number>(arr.length);
  for (let pos = 0; pos < sorted.length;) {
    let end = pos;
    while (end < sorted.length && sorted[end].v === sorted[pos].v) end++;
    const avgRank = (pos + end + 1) / 2; // 1-indexed average rank for the tie group
    for (let k = pos; k < end; k++) r[sorted[k].i] = avgRank;
    pos = end;
  }
  return r;
}

/**
 * k-NN recall: fraction of point i's top-k neighbors in `embA` that also
 * appear in its top-k neighbors in `embB`, averaged over all points.
 */
function knnRecall(embA: Float32Array, embB: Float32Array, n: number, k: number): number {
  let totalRecall = 0;
  for (let i = 0; i < n; i++) {
    const aDists: Array<{ idx: number; d: number }> = [];
    const bDists: Array<{ idx: number; d: number }> = [];
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      aDists.push({ idx: j, d: dist2D(embA, i, j) });
      bDists.push({ idx: j, d: dist2D(embB, i, j) });
    }
    aDists.sort((x, y) => x.d - y.d);
    bDists.sort((x, y) => x.d - y.d);
    const aSet = new Set(aDists.slice(0, k).map((x) => x.idx));
    const bSet = new Set(bDists.slice(0, k).map((x) => x.idx));
    let overlap = 0;
    for (const idx of aSet) if (bSet.has(idx)) overlap++;
    totalRecall += overlap / k;
  }
  return totalRecall / n;
}

// ─── Constants ────────────────────────────────────────────────────────────────

const N_PER_CLUSTER = 24;
const DIM = 6;
const N_NEIGHBORS = 6; // self included, as in umap-learn
const N_EPOCHS = 500;
// Explicit params used by both paths to guarantee identical hyperparameters.
const UMAP_PARAMS = { ...findAB(0.1, 1.0), gamma: 1.0, negativeSampleRate: 5, learningRate: 1.0 };

// ─── Comparison suite ─────────────────────────────────────────────────────────

describe.skipIf(!webGPUAvailable)('WebGPU vs CPU structural equivalence', () => {
  let cpuEmbedding: Float32Array;
  let gpuEmbedding: Float32Array;
  let labels: number[];
  let rerunGpu: () => Promise<Float32Array>;
  const n = N_PER_CLUSTER * 2; // 48

  beforeAll(async () => {
    // Install navigator.gpu in this worker's context only — same pattern as
    // umap-output-gpu.test.ts to avoid affecting other test files.
    const { create } = await import('webgpu');
    const gpuInstance = create([]);
    if (typeof globalThis.navigator === 'undefined') {
      Object.defineProperty(globalThis, 'navigator', {
        value: { gpu: gpuInstance },
        configurable: true,
        writable: true,
      });
    } else {
      (globalThis.navigator as { gpu?: unknown }).gpu = gpuInstance;
    }

    const { vectors, labels: l } = makeTwoClusters(N_PER_CLUSTER, DIM);
    labels = l;

    const { indices, distances } = exactKnn(vectors, N_NEIGHBORS);
    const graph = pruneGraph(computeFuzzySimplicialSet(indices, distances, N_NEIGHBORS), N_EPOCHS);
    const epochsPerSample = computeEpochsPerSample(graph.vals, N_EPOCHS);

    // Shared deterministic initial embedding — both paths start from the same
    // coordinates so any difference in the final embedding reflects only the
    // arithmetic and update-ordering differences between implementations.
    const sharedInitial = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      const cx = labels[i] === 0 ? -4.0 : 4.0;
      sharedInitial[i * 2] = cx + Math.sin(i * 0.9) * 0.5;
      sharedInitial[i * 2 + 1] = Math.cos(i * 1.3) * 0.5;
    }

    // Seed both paths from the same fixed RNG so the comparison is
    // deterministic run-to-run. The two paths still draw *different* random
    // negative-sample vertices (the CPU draws directly from the stream while
    // the GPU derives per-edge xorshift seeds), so this is not a numeric
    // equality test — it keeps the structural metrics below reproducible
    // instead of flaky across the 0.8 threshold.
    const SEED = 99;

    // ── CPU path ─────────────────────────────────────────────────────────────
    // cpuSgd mutates the embedding in-place; give it its own copy.
    cpuEmbedding = sharedInitial.slice();
    cpuSgd(
      cpuEmbedding,
      graph,
      epochsPerSample,
      n,
      2,
      N_EPOCHS,
      UMAP_PARAMS,
      undefined,
      makeRng(SEED)
    );

    // ── GPU path ─────────────────────────────────────────────────────────────
    // gpuSgd.optimize() returns a new Float32Array; pass a fresh copy of the
    // initial embedding so both paths start from the same point.
    const gpuSgd = new GPUSgd();
    await gpuSgd.init();
    rerunGpu = () =>
      gpuSgd.optimize(
        sharedInitial.slice(),
        new Uint32Array(graph.rows),
        new Uint32Array(graph.cols),
        epochsPerSample,
        n,
        2, // nComponents
        N_EPOCHS,
        UMAP_PARAMS,
        undefined,
        makeRng(SEED)
      );
    gpuEmbedding = await rerunGpu();
  });

  it('the GPU path is deterministic for a seeded rng', async () => {
    // Forces are summed as fixed-point integers, so the order in which
    // invocations add them does not change the result.
    const again = await rerunGpu();
    expect(Array.from(again)).toEqual(Array.from(gpuEmbedding));
  });

  // ── 1. Numerical sanity ───────────────────────────────────────────────────

  it('both embeddings contain only finite values (no NaN or Inf)', () => {
    for (let i = 0; i < n * 2; i++) {
      expect(isFinite(cpuEmbedding[i])).toBe(true);
      expect(isFinite(gpuEmbedding[i])).toBe(true);
    }
  });

  // ── 2. Independent cluster structure ─────────────────────────────────────

  it('both embeddings place every point closer to its own cluster centroid', () => {
    for (const emb of [cpuEmbedding, gpuEmbedding]) {
      const centA = [0, 0];
      const centB = [0, 0];
      for (let i = 0; i < n; i++) {
        const t = labels[i] === 0 ? centA : centB;
        t[0] += emb[i * 2];
        t[1] += emb[i * 2 + 1];
      }
      centA[0] /= N_PER_CLUSTER;
      centA[1] /= N_PER_CLUSTER;
      centB[0] /= N_PER_CLUSTER;
      centB[1] /= N_PER_CLUSTER;

      for (let i = 0; i < n; i++) {
        const px = emb[i * 2],
          py = emb[i * 2 + 1];
        const dA = Math.hypot(px - centA[0], py - centA[1]);
        const dB = Math.hypot(px - centB[0], py - centB[1]);
        if (labels[i] === 0) {
          expect(dA).toBeLessThan(dB);
        } else {
          expect(dB).toBeLessThan(dA);
        }
      }
    }
  });

  // ── 3. Cross-implementation agreement ────────────────────────────────────

  it('within-cluster distance rank-order agrees between CPU and GPU (Spearman r > 0.8)', () => {
    const cpuDists = withinClusterDistances(cpuEmbedding, labels);
    const gpuDists = withinClusterDistances(gpuEmbedding, labels);
    const r = spearmanCorrelation(cpuDists, gpuDists);
    console.log('within-cluster Spearman r (CPU vs GPU):', r.toFixed(3));
    expect(r).toBeGreaterThan(0.8);
  });

  it('5-NN recall between CPU and GPU embeddings exceeds 80 %', () => {
    const recall = knnRecall(cpuEmbedding, gpuEmbedding, n, 5);
    expect(recall).toBeGreaterThan(0.8);
  });

  it("both implementations agree on the cluster label of each point's nearest neighbour", () => {
    for (let i = 0; i < n; i++) {
      let cpuMinDist = Infinity,
        cpuNNLabel = -1;
      let gpuMinDist = Infinity,
        gpuNNLabel = -1;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const dc = dist2D(cpuEmbedding, i, j);
        const dg = dist2D(gpuEmbedding, i, j);
        if (dc < cpuMinDist) {
          cpuMinDist = dc;
          cpuNNLabel = labels[j];
        }
        if (dg < gpuMinDist) {
          gpuMinDist = dg;
          gpuNNLabel = labels[j];
        }
      }
      // Both implementations must agree with the ground-truth cluster label
      // and with each other.
      expect(cpuNNLabel).toBe(labels[i]);
      expect(gpuNNLabel).toBe(labels[i]);
      expect(cpuNNLabel).toBe(gpuNNLabel);
    }
  });
});

// ─── Quality against umap-learn ───────────────────────────────────────────────

interface QualityFixture {
  data: number[][];
  qualityNNeighbors: number;
  quality: Array<{ seed: number; trustworthiness: number; knnPreservation: number }>;
}

describe.skipIf(!webGPUAvailable)('WebGPU embedding quality vs umap-learn', () => {
  it('trustworthiness is within 0.01 of umap-learn on the parity dataset', async () => {
    // Reuse the GPU instance installed above when there is one: replacing it
    // lets the old instance be garbage-collected while the cached device
    // created from it is still in use, which can crash the worker.
    if (!(globalThis.navigator as { gpu?: unknown } | undefined)?.gpu) {
      const { create } = await import('webgpu');
      Object.defineProperty(globalThis, 'navigator', {
        value: { gpu: create([]) },
        configurable: true,
        writable: true,
      });
    }

    const here = dirname(fileURLToPath(import.meta.url));
    const fx: QualityFixture = JSON.parse(
      readFileSync(join(here, 'fixtures', 'umap-learn-parity.json'), 'utf8')
    );
    const { data, qualityNNeighbors: k, quality } = fx;
    const n = data.length;
    const nEpochs = 500;
    const knn = exactKnn(data, k);
    const graph = pruneGraph(computeFuzzySimplicialSet(knn.indices, knn.distances, k), nEpochs);
    const eps = computeEpochsPerSample(graph.vals, nEpochs);

    const gpu = new GPUSgd();
    await gpu.init();
    let sumT = 0;
    let sumP = 0;
    for (const { seed } of quality) {
      const rng = makeRng(seed);
      const init = spectralInit(graph, n, 2, rng, data);
      const emb = await gpu.optimize(
        init,
        new Uint32Array(graph.rows),
        new Uint32Array(graph.cols),
        eps,
        n,
        2,
        nEpochs,
        UMAP_PARAMS,
        undefined,
        rng
      );
      sumT += trustworthiness(data, rowsOf(emb, 2), k);
      sumP += knnPreservation(data, rowsOf(emb, 2), k);
    }
    const gpuT = sumT / quality.length;
    const gpuP = sumP / quality.length;
    const refT = quality.reduce((s, q) => s + q.trustworthiness, 0) / quality.length;
    const refP = quality.reduce((s, q) => s + q.knnPreservation, 0) / quality.length;
    console.log(
      `quality (k=${k}, ${quality.length} seeds): umap-learn T=${refT.toFixed(4)} P=${refP.toFixed(4)}; ` +
        `GPU T=${gpuT.toFixed(4)} P=${gpuP.toFixed(4)}`
    );
    expect(gpuT).toBeGreaterThan(refT - 0.01);
    expect(gpuP).toBeGreaterThan(refP - 0.03);
  });
});
