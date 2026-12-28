/**
 * Training and query k-nearest-neighbor search, on WebGPU or on the CPU, under one of the
 * metrics of `metric.ts`.
 *
 * For exact search both backends agree up to near-ties: the GPU accumulates
 * distances in float32, the CPU in float64, so two candidates whose
 * distances differ by about a float32 rounding error can swap places.
 */
import { cpuKnn } from './fallback/cpu-knn.js';
import {
  cpuDescent,
  descentPlan,
  refinementPlan,
  refinementSalt,
  type DescentPlan,
} from './nn-descent.js';
import { gpuDescent, gpuDescentLists, type ResidentPlan } from './gpu/nn-descent.js';
import { ResidentKnn } from './gpu/resident-knn.js';
import { gpuKnn, packRows } from './gpu/knn.js';
import { gpuBlockKnn, useBlocks } from './gpu/knn-blocks.js';
import { fallBackToCpu, getGPUDevice, isWebGPUAvailable } from './gpu/device.js';
import {
  angularRows,
  distanceConversion,
  isAngular,
  kernelOf,
  kernelToDistance,
  metricDistance,
} from './metric.js';
import type { UMAPMetric } from './metric.js';
import type { UMAPBackend } from './layout-run.js';
import { FLT_MAX, type VectorRows } from './input.js';

/**
 * Neighbor lists, row-major `nRows × k`: row `i` is `[i * k, (i + 1) * k)`,
 * sorted by (distance, index). For a training set, each row starts with the
 * point itself at distance 0 (`k` counts it, as umap-learn's `n_neighbors`).
 *
 * @internal
 */
export interface KnnLists {
  indices: Int32Array;
  /** Distances under the search's metric (Euclidean ones are not squared). */
  distances: Float32Array;
  nRows: number;
  k: number;
  /** Where the search ran. */
  backend: 'gpu' | 'cpu';
  algorithm: ActiveKnnAlgorithm;
}

/**
 * How a model's training neighbor lists were obtained: a search of the data
 * (`'exact'`, `'nn-descent'`), or the previous model's lists on new data,
 * improved (`'refined'`) or only re-measured (`'reused'`). See `RefitOptions`.
 */
export type ActiveKnnAlgorithm = 'exact' | 'nn-descent' | 'refined' | 'reused';

/**
 * Smallest search, in multiply-adds, for which `backend: 'auto'` runs the
 * k-NN on the GPU: `n (n - 1) / 2 · dim` for a training set of `n` points
 * (each pair once), `m · n · dim` for `m` new points in `transform()`.
 *
 * @internal
 */
export const AUTO_GPU_KNN_MIN_WORK = 5e7;

/** Multiply-adds of an exact search; see `AUTO_GPU_KNN_MIN_WORK`. @internal */
export function knnWork(nTrain: number, dim: number, nQueries: number | null): number {
  return (nQueries === null ? (nTrain * (nTrain - 1)) / 2 : nQueries * nTrain) * dim;
}

/**
 * Fewest new points in `transform()` for which `backend: 'auto'` searches on
 * the GPU, whose time barely depends on the number of queries.
 *
 * @internal
 */
export const AUTO_GPU_KNN_MIN_QUERIES = 48;

/**
 * Resolve `'auto'` for a search of `work` multiply-adds, over `nQueries` new
 * points or (null) the training set itself.
 *
 * @internal
 */
export function resolveKnnBackend(
  backend: UMAPBackend,
  work: number,
  nQueries: number | null = null
): 'gpu' | 'cpu' {
  if (backend !== 'auto') return backend;
  if (nQueries !== null && nQueries < AUTO_GPU_KNN_MIN_QUERIES) return 'cpu';
  return isWebGPUAvailable() && work >= AUTO_GPU_KNN_MIN_WORK ? 'gpu' : 'cpu';
}

/** Copy validated rows into one row-major float32 matrix. @internal */
export function flattenRows(rows: VectorRows, dim: number): Float32Array {
  const out = new Float32Array(rows.length * dim);
  for (let i = 0; i < rows.length; i++) out.set(rows[i], i * dim);
  return out;
}

function maxAbs(data: Float32Array): number {
  let m = 0;
  for (let i = 0; i < data.length; i++) {
    const v = Math.abs(data[i]);
    if (v > m) m = v;
  }
  return m;
}

/** Training neighbor search strategy. Queries always use exact search. */
export type KnnAlgorithm = 'auto' | 'exact' | 'nn-descent';

/** @internal */
export function useDescent(
  algorithm: KnnAlgorithm,
  n: number,
  k: number,
  backend: 'cpu' | 'gpu'
): boolean {
  if (algorithm === 'exact' || k === 1 || k === n) return false;
  // At fixed k the descent work is near-linear in n but quadratic in the
  // candidate width. Tiled exact search remains faster for longer on GPUs.
  const threshold = backend === 'gpu' ? 65_536 : 4096;
  return algorithm === 'nn-descent' || (n >= Math.max(threshold, 8 * k * k) && k <= 64);
}

/** Arguments of `computeKnn`. @internal */
export interface KnnSearch {
  /** Training rows, row-major `n × dim`. */
  train: Float32Array;
  n: number;
  dim: number;
  /** Entries per row; `1 <= k <= n`. */
  k: number;
  /**
   * Rows to find neighbors for, row-major `m × dim`. Omitted: the training
   * rows themselves, each listing itself first.
   */
  queries?: Float32Array;
  backend: UMAPBackend;
  algorithm?: KnnAlgorithm;
  seed?: number;
  /**
   * Training lists only: start from these lists of the same `n` points (at
   * any width) instead of searching, and run `rounds` NN-descent rounds from
   * them. 0 rounds keeps the neighbors and updates their distances and order.
   */
  start?: { lists: KnnLists; rounds: number };
  /** Default: `'euclidean'`. */
  metric?: UMAPMetric;
  /** Checked between blocks of rows on the CPU, and after a GPU search. */
  signal?: AbortSignal;
}

/**
 * The matrices a search with `metric` scans: the data itself, or for cosine
 * and correlation its unit rows (see `angularRows`), padded to a multiple of
 * `align` floats per row, which is then their `dim`.
 */
function searchRows(
  search: KnnSearch,
  metric: UMAPMetric,
  align: number
): { train: Float32Array; queries: Float32Array | null; dim: number } {
  const { train, n, dim, queries } = search;
  if (!isAngular(metric)) return { train, queries: queries ?? null, dim };
  const sets = [{ data: train, n }];
  if (queries) sets.push({ data: queries, n: queries.length / dim });
  const { rows, stride } = angularRows(sets, dim, metric === 'correlation', align);
  return { train: rows[0], queries: queries ? rows[1] : null, dim: stride };
}

// Recheck the angular cutoff on original rows. For example, float32 unit
// vectors can put [1, 1] and [-1, -1] just below distance 2, connecting
// components that should be disjoint. Only the far end of a row can qualify.
function searchDistances(
  search: KnnSearch,
  metric: UMAPMetric,
  indices: Int32Array | Uint32Array,
  raw: Float32Array | Float64Array
): Float32Array {
  const out = kernelToDistance(raw, metric);
  if (!isAngular(metric)) return out;
  const { train, queries, dim, k } = search;
  const q = queries ?? train;
  for (let end = k; end <= out.length; end += k) {
    for (let e = end - 1; e >= end - k && out[e] >= 2 - 1e-5; e--) {
      const a = (end / k - 1) * dim;
      const id = indices[e];
      const b = id * dim;
      const d = Math.fround(
        metricDistance(q.subarray(a, a + dim), train.subarray(b, b + dim), metric)
      );
      // Rounding near the cutoff can invert adjacent candidates. Restore the
      // order of the corrected suffix before taking a cached prefix.
      let pos = e;
      while (pos + 1 < end && (out[pos + 1] < d || (out[pos + 1] === d && indices[pos + 1] < id))) {
        out[pos] = out[pos + 1];
        indices[pos] = indices[pos + 1];
        pos++;
      }
      out[pos] = d;
      indices[pos] = id;
    }
  }
  return out;
}

function refitAlgorithm(rounds: number): ActiveKnnAlgorithm {
  return rounds > 0 ? 'refined' : 'reused';
}

/** The seed of a search. Draws one when the search has none. */
function seedOf(search: { seed?: number }): number {
  return search.seed ?? Math.floor(Math.random() * 2 ** 32);
}

/**
 * Training or query k-NN on the backend `search.backend` resolves to (see
 * `resolveKnnBackend`). `'gpu'` throws if WebGPU fails or the data does not
 * fit the GPU; `'auto'` then falls back to the CPU with a console warning.
 *
 * @internal
 */
export async function computeKnn(search: KnnSearch): Promise<KnnLists> {
  const { n, dim, k, queries, backend, signal, start } = search;
  const metric = search.metric ?? 'euclidean';
  const nQueries = queries ? queries.length / dim : null;
  const nRows = nQueries ?? n;
  if (!Number.isInteger(k) || k < 1 || k > n) {
    throw new Error(`UMAP: k-NN size must be an integer in [1, ${n}], got ${k}`);
  }
  signal?.throwIfAborted();

  const checkpoint = async () => {
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    signal?.throwIfAborted();
  };
  const selected = resolveKnnBackend(backend, knnWork(n, dim, nQueries), nQueries);
  const approximate = !queries && useDescent(search.algorithm ?? 'exact', n, k, selected);
  const prepared = start || approximate ? searchRows(search, metric, 1) : null;
  let algorithm: ActiveKnnAlgorithm = 'exact';
  let plan: DescentPlan | null = null;
  if (start) {
    const { lists, rounds } = start;
    algorithm = refitAlgorithm(rounds);
    plan = refinementPlan(lists.indices, lists.k, n, k, rounds, seedOf(search));
  } else if (prepared) {
    algorithm = 'nn-descent';
    plan = await descentPlan(prepared.train, n, prepared.dim, k, seedOf(search), checkpoint);
  }

  if (selected === 'gpu') {
    try {
      const device = await searchDevice(search, metric);
      const r =
        prepared && plan
          ? await gpuDescent(
              device,
              prepared.train,
              prepared.dim,
              k,
              kernelOf(metric),
              plan,
              signal
            )
          : await gpuSearch(device, search, metric, checkpoint);
      signal?.throwIfAborted();
      return {
        indices: new Int32Array(r.indices.buffer, r.indices.byteOffset, r.indices.length),
        distances: searchDistances(search, metric, r.indices, r.dists),
        nRows,
        k,
        backend: 'gpu',
        algorithm,
      };
    } catch (err) {
      fallBackToCpu(err, backend, 'k-NN', signal);
      if (!plan && !queries && search.algorithm === 'auto') {
        return computeKnn({ ...search, backend: 'cpu' });
      }
    }
  }

  const rows = prepared ?? searchRows(search, metric, 4);
  const r = plan
    ? await cpuDescent(rows.train, rows.dim, k, kernelOf(metric), plan, checkpoint)
    : await cpuKnn(rows.train, n, rows.dim, k, rows.queries, checkpoint, kernelOf(metric));
  signal?.throwIfAborted();
  return {
    indices: r.indices,
    distances: searchDistances(search, metric, r.indices, r.dists),
    nRows,
    k,
    backend: 'cpu',
    algorithm,
  };
}

/**
 * `computeKnn` with a `start`, always on the GPU, leaving the refined lists
 * there. The starting lists are used in place if they are on the GPU at the
 * same width. Rejects if the GPU cannot do it.
 *
 * @internal
 */
export async function refineOnGpu(
  search: Omit<KnnSearch, 'queries' | 'start' | 'algorithm' | 'backend'>,
  start: { lists: KnnLists | ResidentKnn; rounds: number }
): Promise<ResidentKnn> {
  const { train, n, dim, k, signal } = search;
  const metric = search.metric ?? 'euclidean';
  const { lists, rounds } = start;
  // Only what the distances need: the result must not hold the lists it
  // started from, nor the signal.
  const source: KnnSearch = { train, n, dim, k, metric, backend: 'gpu' };
  const device = await searchDevice(source, metric);
  const seed = seedOf(search);
  let plan: ResidentPlan;
  if (lists instanceof ResidentKnn && lists.usableOn(device) && lists.k === k) {
    const salt = refinementSalt(seed);
    plan = { n, width: k, leaf: 0, trees: 0, rounds, forest: lists.ids, salt };
  } else {
    const from = lists instanceof ResidentKnn ? await lists.read() : lists;
    plan = refinementPlan(from.indices, from.k, n, k, rounds, seed);
  }
  const rows = searchRows(source, metric, 1);
  const kept = await gpuDescentLists(device, rows.train, rows.dim, kernelOf(metric), plan, signal);
  return new ResidentKnn(
    device,
    kept.ids,
    kept.distances,
    n,
    k,
    refitAlgorithm(rounds),
    distanceConversion(metric),
    (indices, raw) => searchDistances(source, metric, indices, raw)
  );
}

async function searchDevice(search: KnnSearch, metric: UMAPMetric) {
  const { train, dim, queries } = search;
  if (!isWebGPUAvailable()) {
    throw new Error('WebGPU is not available (navigator.gpu is missing)');
  }
  // float32 accumulation: a sum of `dim` terms, each from a difference of at
  // most 2·max|x|, must stay finite. Cosine and correlation search unit rows,
  // which cannot overflow.
  if (!isAngular(metric)) {
    const largest = Math.max(maxAbs(train), queries ? maxAbs(queries) : 0);
    if (metric === 'manhattan' && dim * 2 * largest > FLT_MAX / 2) {
      throw new Error(
        `values up to ${largest} overflow float32 Manhattan distances in ${dim} dimensions`
      );
    }
    if (metric === 'euclidean' && dim * (2 * largest) ** 2 > FLT_MAX / 2) {
      throw new Error(
        `values up to ${largest} overflow float32 squared distances in ${dim} dimensions`
      );
    }
  }
  const device = await getGPUDevice();
  if (!device) throw new Error('no WebGPU adapter is available');
  return device;
}

async function gpuSearch(
  device: GPUDevice,
  search: KnnSearch,
  metric: UMAPMetric,
  checkpoint: () => Promise<void>
) {
  const { n, dim, k, queries } = search;
  if (!queries && useBlocks(device, n, dim, k)) {
    const { train, dim: width } = searchRows(search, metric, 1);
    const kernel = kernelOf(metric);
    return gpuBlockKnn(device, train, n, width, k, kernel, checkpoint, search.signal);
  }
  const nQueries = queries ? queries.length / dim : n;
  const rows = searchRows(search, metric, 16);
  return gpuKnn(
    device,
    packRows(rows.train, n, rows.dim),
    k,
    rows.queries ? packRows(rows.queries, nQueries, rows.dim) : null,
    { kernel: kernelOf(metric), signal: search.signal }
  );
}
