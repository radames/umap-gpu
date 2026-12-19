/**
 * Exact k-nearest-neighbor search (Euclidean), on WebGPU or on the CPU.
 *
 * Both backends return the same lists up to near-ties: the GPU accumulates
 * squared distances in float32, the CPU in float64, so two candidates whose
 * distances differ by about a float32 rounding error can swap places.
 */
import { cpuKnn } from './fallback/cpu-knn.js';
import { gpuKnn, gpuKnnMaxBufferBytes, packRows } from './gpu/knn.js';
import { getGPUDevice, isWebGPUAvailable } from './gpu/device.js';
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
  /** Euclidean distances (not squared). */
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
  /** Checked between blocks of rows on the CPU, and after a GPU search. */
  signal?: AbortSignal;
}

/**
 * Exact k-NN on the backend `search.backend` resolves to (see
 * `resolveKnnBackend`). `'gpu'` throws if WebGPU fails or the data does not
 * fit the GPU; `'auto'` then falls back to the CPU with a console warning.
 *
 * @internal
 */
export async function computeKnn(search: KnnSearch): Promise<KnnLists> {
  const { train, n, dim, k, queries, backend, signal } = search;
  const nQueries = queries ? queries.length / dim : null;
  const nRows = nQueries ?? n;
  if (!Number.isInteger(k) || k < 1 || k > n) {
    throw new Error(`UMAP: k-NN size must be an integer in [1, ${n}], got ${k}`);
  }
  throwIfAborted(signal);

  if (resolveKnnBackend(backend, knnWork(n, dim, nQueries)) === 'gpu') {
    try {
      const sq = await gpuSearch(search);
      throwIfAborted(signal);
      const distances = new Float32Array(sq.sqDistances.length);
      for (let i = 0; i < distances.length; i++) distances[i] = Math.sqrt(sq.sqDistances[i]);
      return {
        indices: new Int32Array(sq.indices.buffer, sq.indices.byteOffset, sq.indices.length),
        distances,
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

  const sq = await cpuKnn(train, n, dim, k, queries ?? null, async () => {
    await yieldToEventLoop();
    throwIfAborted(signal);
  });
  throwIfAborted(signal);
  const distances = new Float32Array(sq.sqDistances.length);
  for (let i = 0; i < distances.length; i++) distances[i] = Math.sqrt(sq.sqDistances[i]);
  return { indices: sq.indices, distances, nRows, k, backend: 'cpu' };
}

async function gpuSearch(search: KnnSearch) {
  const { train, n, dim, k, queries } = search;
  if (!isWebGPUAvailable()) {
    throw new Error('WebGPU is not available (navigator.gpu is missing)');
  }
  // float32 squared distances: a sum of `dim` squared differences, each
  // difference at most 2·max|x|, must stay finite.
  const largest = Math.max(maxAbs(train), queries ? maxAbs(queries) : 0);
  if (dim * (2 * largest) ** 2 > FLT_MAX / 2) {
    throw new Error(
      `values up to ${largest} overflow float32 squared distances in ${dim} dimensions`
    );
  }
  const device = await getGPUDevice();
  if (!device) throw new Error('no WebGPU adapter is available');
  const nQueries = queries ? queries.length / dim : n;
  const bytes = gpuKnnMaxBufferBytes(n, nQueries, dim, k);
  const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  if (bytes > limit) {
    throw new Error(`the k-NN needs a ${bytes}-byte buffer; this device's limit is ${limit} bytes`);
  }
  return gpuKnn(
    device,
    packRows(train, n, dim),
    k,
    queries ? packRows(queries, nQueries, dim) : null
  );
}
