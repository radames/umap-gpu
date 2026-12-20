/**
 * Exact k-nearest-neighbor search, on WebGPU or on the CPU, under one of the
 * metrics of `metric.ts`.
 *
 * Both backends return the same lists up to near-ties: the GPU accumulates
 * distances in float32, the CPU in float64, so two candidates whose
 * distances differ by about a float32 rounding error can swap places.
 */
import { cpuKnn } from './fallback/cpu-knn.js';
import { gpuKnn, gpuKnnMaxBufferBytes, packRows } from './gpu/knn.js';
import { getGPUDevice, isWebGPUAvailable } from './gpu/device.js';
import { angularRows, isAngular, kernelOf, kernelToDistance } from './metric.js';
import type { UMAPMetric } from './metric.js';
import type { UMAPBackend } from './layout-run.js';
import type { VectorRows } from './input.js';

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
}

/**
 * Smallest search, in multiply-adds, for which `backend: 'auto'` runs the
 * k-NN on the GPU: `n (n - 1) / 2 · dim` for a training set of `n` points
 * (each pair once), `m · n · dim` for `m` new points in `transform()`.
 *
 * Below it the CPU takes less than about 100 ms, which is roughly what a GPU
 * search costs at minimum in Firefox (its readback alone) and what pipeline
 * compilation costs on first use in Firefox and Safari. Above it the CPU time
 * grows with n² while the GPU stays far below it in Chrome and Safari. See
 * docs/guide/configuration.md for the measurements.
 *
 * @internal
 */
export const AUTO_GPU_KNN_MIN_WORK = 5e7;

/** Multiply-adds of an exact search; see `AUTO_GPU_KNN_MIN_WORK`. @internal */
export function knnWork(nTrain: number, dim: number, nQueries: number | null): number {
  return (nQueries === null ? (nTrain * (nTrain - 1)) / 2 : nQueries * nTrain) * dim;
}

/** Resolve `'auto'` for a search of `work` multiply-adds. @internal */
export function resolveKnnBackend(backend: UMAPBackend, work: number): 'gpu' | 'cpu' {
  if (backend === 'cpu') return 'cpu';
  if (backend === 'gpu') return 'gpu';
  return isWebGPUAvailable() && work >= AUTO_GPU_KNN_MIN_WORK ? 'gpu' : 'cpu';
}

/** Copy validated rows into one row-major float32 matrix. @internal */
export function flattenRows(rows: VectorRows, dim: number): Float32Array {
  const out = new Float32Array(rows.length * dim);
  for (let i = 0; i < rows.length; i++) out.set(rows[i], i * dim);
  return out;
}

/** Row views of a row-major matrix (no copy). @internal */
export function rowViews(data: Float32Array, n: number, dim: number): Float32Array[] {
  const rows: Float32Array[] = new Array(n);
  for (let i = 0; i < n; i++) rows[i] = data.subarray(i * dim, (i + 1) * dim);
  return rows;
}

/**
 * The first `k` columns of each row of `lists`, as views. With exact search
 * these are the lists a search for `k` neighbors returns.
 *
 * @internal
 */
export function listRows(
  lists: KnnLists,
  k: number
): { indices: Int32Array[]; distances: Float32Array[] } {
  const { nRows, k: width } = lists;
  const indices: Int32Array[] = new Array(nRows);
  const distances: Float32Array[] = new Array(nRows);
  for (let i = 0; i < nRows; i++) {
    indices[i] = lists.indices.subarray(i * width, i * width + k);
    distances[i] = lists.distances.subarray(i * width, i * width + k);
  }
  return { indices, distances };
}

/** Largest float32 value. */
const FLT_MAX = 3.4028234663852886e38;

function maxAbs(data: Float32Array): number {
  let m = 0;
  for (let i = 0; i < data.length; i++) {
    const v = Math.abs(data[i]);
    if (v > m) m = v;
  }
  return m;
}

function describe(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function throwIfAborted(signal: AbortSignal | undefined): void {
  if (!signal?.aborted) return;
  throw signal.reason ?? new DOMException('The operation was aborted.', 'AbortError');
}

function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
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

/**
 * Exact k-NN on the backend `search.backend` resolves to (see
 * `resolveKnnBackend`). `'gpu'` throws if WebGPU fails or the data does not
 * fit the GPU; `'auto'` then falls back to the CPU with a console warning.
 *
 * @internal
 */
export async function computeKnn(search: KnnSearch): Promise<KnnLists> {
  const { n, dim, k, queries, backend, signal } = search;
  const metric = search.metric ?? 'euclidean';
  const nQueries = queries ? queries.length / dim : null;
  const nRows = nQueries ?? n;
  if (!Number.isInteger(k) || k < 1 || k > n) {
    throw new Error(`UMAP: k-NN size must be an integer in [1, ${n}], got ${k}`);
  }
  throwIfAborted(signal);

  if (resolveKnnBackend(backend, knnWork(n, dim, nQueries)) === 'gpu') {
    try {
      const r = await gpuSearch(search, metric);
      throwIfAborted(signal);
      return {
        indices: new Int32Array(r.indices.buffer, r.indices.byteOffset, r.indices.length),
        distances: kernelToDistance(r.dists, metric),
        nRows,
        k,
        backend: 'gpu',
      };
    } catch (err) {
      if (signal?.aborted) throw err;
      if (backend === 'gpu') {
        throw new Error(`UMAP: backend 'gpu' was requested but WebGPU failed: ${describe(err)}`);
      }
      console.warn('WebGPU k-NN failed, falling back to CPU:', err);
    }
  }

  const rows = searchRows(search, metric, 4);
  const r = await cpuKnn(
    rows.train,
    n,
    rows.dim,
    k,
    rows.queries,
    async () => {
      await yieldToEventLoop();
      throwIfAborted(signal);
    },
    kernelOf(metric)
  );
  throwIfAborted(signal);
  return {
    indices: r.indices,
    distances: kernelToDistance(r.dists, metric),
    nRows,
    k,
    backend: 'cpu',
  };
}

async function gpuSearch(search: KnnSearch, metric: UMAPMetric) {
  const { train, n, dim, k, queries } = search;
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
  const nQueries = queries ? queries.length / dim : n;
  const rows = searchRows(search, metric, 16);
  const bytes = gpuKnnMaxBufferBytes(n, nQueries, rows.dim, k);
  const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  if (bytes > limit) {
    throw new Error(`the k-NN needs a ${bytes}-byte buffer; this device's limit is ${limit} bytes`);
  }
  return gpuKnn(
    device,
    packRows(rows.train, n, rows.dim),
    k,
    rows.queries ? packRows(rows.queries, nQueries, rows.dim) : null,
    { kernel: kernelOf(metric) }
  );
}
