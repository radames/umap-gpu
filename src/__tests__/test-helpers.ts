import { makeRng } from '../rng';
import type { KnnLists } from '../knn';

export function randomMatrix(n: number, dim: number, seed: number): Float32Array {
  const rng = makeRng(seed);
  const out = new Float32Array(n * dim);
  for (let i = 0; i < out.length; i++) out[i] = rng() * 2 - 1;
  return out;
}

/** Points on a smooth surface that moves with `t`, with new noise per frame. */
export function movingSurface(t: number, points: number, dim: number): Float32Array {
  const place = makeRng(5);
  const noise = makeRng(1000 + t);
  const out = new Float32Array(points * dim);
  for (let i = 0; i < points; i++) {
    const u = place() * 6;
    const v = place() * 6;
    for (let c = 0; c < dim; c++) {
      out[i * dim + c] =
        Math.sin(u * (1 + (c % 3) / 2) + c + t * 0.04) +
        Math.cos(v * (1 + (c % 4) / 3) + 2 * c - t * 0.05) +
        0.02 * (noise() - 0.5);
    }
  }
  return out;
}

/**
 * Set `navigator.gpu` in the calling test file's worker. Call it from
 * `beforeAll`, so that other tests keep running without WebGPU.
 */
export async function installWebGPU(): Promise<void> {
  const { create } = await import('webgpu');
  const gpu = create([]);
  if (typeof globalThis.navigator === 'undefined') {
    Object.defineProperty(globalThis, 'navigator', { value: { gpu }, configurable: true });
  } else {
    (globalThis.navigator as { gpu?: unknown }).gpu = gpu;
  }
}

/**
 * Small integers around 8 shared centres. Every distance is an exact integer
 * in float32 and float64, with many ties, and most candidates are far beyond
 * the nearest neighbors, so an exact search can stop early on them.
 */
export function clusteredIntegers(n: number, dim: number, seed: number): Float32Array {
  const rng = makeRng(seed);
  const centres = Float32Array.from({ length: 8 * dim }, () => Math.floor(rng() * 12));
  const out = new Float32Array(n * dim);
  for (let i = 0; i < n; i++) {
    const centre = Math.floor(rng() * 8) * dim;
    for (let c = 0; c < dim; c++) {
      out[i * dim + c] = centres[centre + c] + (rng() < 0.05 ? 1 : 0);
    }
  }
  return out;
}

/**
 * The first `k` columns of each row of `lists`, as views. With exact search
 * these are the lists a search for `k` neighbors returns.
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

/**
 * Exact (brute-force) Euclidean k-NN in umap-learn's convention: each row
 * lists the point itself at column 0 (distance 0) followed by its k - 1
 * nearest other points, ascending.
 */
export function exactKnn(
  vectors: ArrayLike<ArrayLike<number>>,
  k: number
): { indices: number[][]; distances: number[][] } {
  const n = vectors.length;
  const indices: number[][] = [];
  const distances: number[][] = [];
  for (let i = 0; i < n; i++) {
    const others: Array<{ idx: number; d: number }> = [];
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      others.push({ idx: j, d: euclidean(vectors[i], vectors[j]) });
    }
    others.sort((a, b) => a.d - b.d || a.idx - b.idx);
    const top = others.slice(0, k - 1);
    indices.push([i, ...top.map((x) => x.idx)]);
    distances.push([0, ...top.map((x) => x.d)]);
  }
  return { indices, distances };
}

export function euclidean(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let d = 0; d < a.length; d++) {
    const diff = a[d] - b[d];
    s += diff * diff;
  }
  return Math.sqrt(s);
}

/** Row views of a flat row-major embedding. */
export function rowsOf(flat: Float32Array, dim: number): Float32Array[] {
  const out: Float32Array[] = [];
  for (let i = 0; i < flat.length / dim; i++) out.push(flat.subarray(i * dim, (i + 1) * dim));
  return out;
}

/** Indices of each point's k nearest other points (ascending distance). */
function neighborOrder(points: ArrayLike<ArrayLike<number>>): number[][] {
  const n = points.length;
  const out: number[][] = [];
  for (let i = 0; i < n; i++) {
    const d: Array<{ j: number; d: number }> = [];
    for (let j = 0; j < n; j++) if (j !== i) d.push({ j, d: euclidean(points[i], points[j]) });
    d.sort((a, b) => a.d - b.d || a.j - b.j);
    out.push(d.map((x) => x.j));
  }
  return out;
}

/**
 * Trustworthiness of an embedding, as `sklearn.manifold.trustworthiness`:
 * 1 - 2 / (n k (2n - 3k - 1)) * Σ_i Σ_{j ∈ U_k(i)} (r(i, j) - k), where U_k(i)
 * are i's k nearest neighbors in the embedding that are not among its k
 * nearest in the input, and r(i, j) is j's rank by input-space distance.
 */
export function trustworthiness(
  data: ArrayLike<ArrayLike<number>>,
  embedding: ArrayLike<ArrayLike<number>>,
  k: number
): number {
  const n = data.length;
  const inputOrder = neighborOrder(data);
  const embOrder = neighborOrder(embedding);
  let t = 0;
  for (let i = 0; i < n; i++) {
    const rank = new Int32Array(n);
    inputOrder[i].forEach((j, r) => (rank[j] = r + 1));
    for (const j of embOrder[i].slice(0, k)) {
      const excess = rank[j] - k;
      if (excess > 0) t += excess;
    }
  }
  return 1 - (2 / (n * k * (2 * n - 3 * k - 1))) * t;
}

/** Mean fraction of each point's k input-space neighbors kept in the embedding. */
export function knnPreservation(
  data: ArrayLike<ArrayLike<number>>,
  embedding: ArrayLike<ArrayLike<number>>,
  k: number
): number {
  const a = neighborOrder(data);
  const b = neighborOrder(embedding);
  let total = 0;
  for (let i = 0; i < data.length; i++) {
    const set = new Set(a[i].slice(0, k));
    total += b[i].slice(0, k).filter((j) => set.has(j)).length / k;
  }
  return total / data.length;
}
