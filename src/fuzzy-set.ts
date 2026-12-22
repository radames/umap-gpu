/**
 * Fuzzy simplicial set construction, following umap-learn 0.6.1's default
 * ("compatibility") pipeline: `smooth_knn_dist` (bisection),
 * `compute_membership_strengths` and the fuzzy set union in
 * `fuzzy_simplicial_set`.
 *
 * The k-NN input uses umap-learn's convention: each row lists the point's
 * `nNeighbors` nearest points *including the point itself* (normally at
 * column 0, distance 0). Self entries get membership 0 and are dropped.
 *
 * umap-learn runs these kernels in float32 (numba `float32` locals). The
 * arithmetic below rounds through `Math.fround` at the same places so the
 * sigmas, rhos and weights agree with umap-learn to float32 precision.
 */

import type { KnnLists } from './knn.js';

export interface FuzzyGraph {
  rows: Uint32Array; // source node indices
  cols: Uint32Array; // target node indices
  vals: Float32Array; // edge weights
  nVertices: number;
}

const SMOOTH_K_TOLERANCE = 1e-5;
const MIN_K_DIST_SCALE = 1e-3;
/** np.finfo(np.float32).max, umap-learn's NPY_FLOATMAX. */
const FLOAT32_MAX = 3.4028234663852886e38;

const f32 = Math.fround;

// Keep the k-NN matrix flat on the fit/transform path. Its leading k columns
// may be narrower than the stride when maxNeighbors > nNeighbors. The nested
// form is also supported for direct comparisons with umap-learn fixtures.
type Matrix =
  | ArrayLike<number>[]
  | {
      data: Int32Array | Float32Array;
      length: number;
      width: number;
      stride: number;
    };

function rowAt(matrix: Matrix, i: number): ArrayLike<number> {
  if (Array.isArray(matrix)) return matrix[i];
  const start = i * matrix.stride;
  return matrix.data.subarray(start, start + matrix.width);
}

function entryCount(matrix: Matrix): number {
  if (!Array.isArray(matrix)) return matrix.length * matrix.width;
  let count = 0;
  for (const row of matrix) count += row.length;
  return count;
}

/** Per-point sigma and rho, the output of `smoothKnnDist`. @internal */
export interface SmoothedKnn {
  sigmas: Float32Array;
  rhos: Float32Array;
}

/** The first `k` columns of flat k-NN results, as matrices. */
function knnMatrices(lists: KnnLists, k: number) {
  const shape = { length: lists.nRows, width: k, stride: lists.k };
  return {
    indices: { ...shape, data: lists.indices },
    distances: { ...shape, data: lists.distances },
  };
}

/**
 * Sigma and rho of a training graph, for the `smoothed` option of
 * `computeFuzzyGraphFromKnn`.
 *
 * @internal
 */
export function smoothTrainingKnn(
  lists: KnnLists,
  k: number,
  localConnectivity: number,
  disconnectionDistance = Infinity
): SmoothedKnn {
  const { distances } = knnMatrices(lists, k);
  return smoothKnnDist(distances, k, localConnectivity, 64, 1, disconnectionDistance);
}

/** Build a graph directly from flat k-NN results without retaining per-point views.
 * `smoothed` skips the bandwidth search of a training graph: pass what
 * `smoothTrainingKnn` returned for the same lists, `k`, `localConnectivity`
 * and `disconnectionDistance`.
 * @internal
 */
export function computeFuzzyGraphFromKnn(
  lists: KnnLists,
  k: number,
  {
    localConnectivity,
    setOpMixRatio,
    disconnectionDistance,
    bipartite,
    smoothed,
  }: {
    localConnectivity: number;
    setOpMixRatio?: number;
    disconnectionDistance?: number;
    bipartite?: boolean;
    smoothed?: SmoothedKnn;
  }
): FuzzyGraph {
  const { indices, distances } = knnMatrices(lists, k);
  return bipartite
    ? computeTransformFuzzyWeights(indices, distances, k, localConnectivity, disconnectionDistance)
    : computeFuzzySimplicialSet(
        indices,
        distances,
        k,
        setOpMixRatio,
        localConnectivity,
        disconnectionDistance,
        smoothed
      );
}

/**
 * Build the symmetric fuzzy graph of the training data.
 *
 * Mirrors umap-learn's `fuzzy_simplicial_set` with `compatibility_layout=True`:
 * directed membership strengths, then
 * `mix * (P + Pᵀ - P∘Pᵀ) + (1 - mix) * (P∘Pᵀ)`. The result holds both
 * (i, j) and (j, i), sorted by row then column, with zero entries removed —
 * the edge order umap-learn's optimizer walks.
 *
 * @param knnIndices   - Per point, its `nNeighbors` nearest points, self included.
 * @param knnDistances - Matching distances, ascending.
 * @param nNeighbors   - The neighbor count (sets the target `log2(nNeighbors)`).
 * @param setOpMixRatio - 1 = fuzzy union (default), 0 = fuzzy intersection.
 * @param localConnectivity - Number of nearest neighbors assumed fully connected.
 * @param disconnectionDistance - Omit neighbors at or beyond this distance.
 * @param smoothed - Sigmas and rhos already computed from the arguments above.
 */
export function computeFuzzySimplicialSet(
  knnIndices: Matrix,
  knnDistances: Matrix,
  nNeighbors: number,
  setOpMixRatio = 1.0,
  localConnectivity = 1.0,
  disconnectionDistance = Infinity,
  smoothed: SmoothedKnn = smoothKnnDist(
    knnDistances,
    nNeighbors,
    localConnectivity,
    64,
    1,
    disconnectionDistance
  )
): FuzzyGraph {
  const n = knnIndices.length;
  const { sigmas, rhos } = smoothed;
  const transpose = transposedMemberships(
    knnIndices,
    knnDistances,
    sigmas,
    rhos,
    disconnectionDistance
  );
  const combined = fuzzySetOperation(transpose, n, setOpMixRatio);
  return { ...combined, nVertices: n };
}

/**
 * Compute the bipartite fuzzy weights between new (query) points and the
 * training points, for UMAP.transform().
 *
 * Mirrors umap-learn's `transform`: `smooth_knn_dist` with
 * `local_connectivity - 1` (so rho is 0 by default) and bipartite membership
 * strengths, with no symmetrization. Zero weights are dropped; the remaining
 * edges stay in k-NN order.
 *
 * @param knnIndices   - For each new point, the indices of its training neighbors
 * @param knnDistances - For each new point, the distances to those neighbors
 * @param nNeighbors   - Number of neighbors used
 * @param localConnectivity - The model's localConnectivity (1 is subtracted here)
 * @param disconnectionDistance - Omit neighbors at or beyond this distance.
 * @returns FuzzyGraph where rows are new-point indices, cols are training-point indices
 */
export function computeTransformFuzzyWeights(
  knnIndices: Matrix,
  knnDistances: Matrix,
  nNeighbors: number,
  localConnectivity = 1.0,
  disconnectionDistance = Infinity
): FuzzyGraph {
  const { sigmas, rhos } = smoothKnnDist(
    knnDistances,
    nNeighbors,
    Math.max(0, localConnectivity - 1),
    64,
    1,
    disconnectionDistance
  );
  const g = computeMembershipStrengths(
    knnIndices,
    knnDistances,
    sigmas,
    rhos,
    true,
    disconnectionDistance,
    true
  );
  return { ...g, nVertices: knnIndices.length };
}

/**
 * Per-point bandwidth (sigma) and local connectivity distance (rho).
 *
 * Port of umap-learn's `_smooth_knn_dist_bisection`: rho interpolates the
 * `localConnectivity`-th nonzero neighbor distance; sigma is found by
 * bisection (64 steps, tolerance 1e-5) so that
 * `Σ_{j=1..k-1} exp(-max(0, d_j - rho) / sigma) = log2(k) * bandwidth`
 * (column 0, normally the point itself, is skipped), then floored at
 * 1e-3 × the mean neighbor distance.
 *
 * @internal Exposed for tests and the parity fixtures.
 */
export function smoothKnnDist(
  knnDistances: Matrix,
  k: number,
  localConnectivity = 1.0,
  nIter = 64,
  bandwidth = 1.0,
  disconnectionDistance = Infinity
): SmoothedKnn {
  const n = knnDistances.length;
  const sigmas = new Float32Array(n);
  const rhos = new Float32Array(n);
  const target = Math.log2(k) * bandwidth;

  // Reuse one scratch row throughout bisection. Apply the cutoff as if the
  // distance were Infinity, without changing neighbors cached by the model.
  const index = Math.floor(localConnectivity);
  const interpolation = localConnectivity - index;
  let scratch = new Float32Array(k);
  let globalSum = 0;
  let globalCount = 0;
  for (let i = 0; i < n; i++) {
    const row = rowAt(knnDistances, i);
    const width = row.length;
    if (scratch.length < width) scratch = new Float32Array(width);
    let nonZero = 0;
    let rowSum = 0;
    let rowCount = 0;
    let rho = 0;
    let largest = 0;
    for (let j = 0; j < width; j++) {
      const d = f32(row[j]);
      if (d >= disconnectionDistance || !Number.isFinite(d)) {
        scratch[j] = Infinity;
        continue;
      }
      scratch[j] = d;
      rowSum += d;
      rowCount++;
      globalSum += d;
      globalCount++;
      if (d > 0) {
        nonZero++;
        largest = Math.max(largest, d);
        if (nonZero === index) rho = d;
        if (nonZero === index + 1 && (index === 0 || interpolation > SMOOTH_K_TOLERANCE)) {
          rho = f32(rho + interpolation * f32(d - rho));
        }
      }
    }
    if (nonZero < localConnectivity) rho = largest;
    rhos[i] = rho;
    for (let j = 1; j < width; j++) scratch[j] -= rho;
    let lo = 0;
    let hi = FLOAT32_MAX;
    let mid = 1;
    for (let it = 0; it < nIter; it++) {
      let psum = 0;
      for (let j = 1; j < width; j++) {
        const d = scratch[j];
        psum = d > 0 ? f32(psum + f32(Math.exp(-f32(d / mid)))) : f32(psum + 1);
      }
      if (Math.abs(psum - target) < SMOOTH_K_TOLERANCE) break;
      if (psum > target) {
        hi = mid;
        mid = f32(f32(lo + hi) / 2);
      } else {
        lo = mid;
        mid = hi >= FLOAT32_MAX ? f32(mid * 2) : f32(f32(lo + hi) / 2);
      }
    }

    sigmas[i] = rho > 0 ? Math.max(mid, MIN_K_DIST_SCALE * (rowSum / rowCount)) : mid;
  }
  // The rho == 0 floor needs a global mean. Postponing it saves a pass over k-NN.
  const floor = globalCount > 0 ? MIN_K_DIST_SCALE * (globalSum / globalCount) : 0;
  for (let i = 0; i < n; i++) {
    if (rhos[i] === 0 && sigmas[i] < floor) sigmas[i] = floor;
  }
  return { sigmas, rhos };
}

/**
 * Directed membership strengths `exp(-max(0, d - rho) / sigma)`, as a COO
 * list in k-NN order (zeros included, like umap-learn before
 * `eliminate_zeros`). Entries with a negative index (missing neighbors) are
 * skipped. With `bipartite = false` a point's entry for itself is 0.
 *
 * @internal Exposed for tests and the parity fixtures.
 */
export function computeMembershipStrengths(
  knnIndices: Matrix,
  knnDistances: Matrix,
  sigmas: Float32Array,
  rhos: Float32Array,
  bipartite: boolean,
  disconnectionDistance = Infinity,
  dropZeros = false
): { rows: Uint32Array; cols: Uint32Array; vals: Float32Array } {
  const total = entryCount(knnIndices);
  const rows = new Uint32Array(total);
  const cols = new Uint32Array(total);
  const vals = new Float32Array(total);

  let e = 0;
  for (let i = 0; i < knnIndices.length; i++) {
    const idx = rowAt(knnIndices, i);
    const dist = rowAt(knnDistances, i);
    const rho = rhos[i];
    const sigma = sigmas[i];
    for (let j = 0; j < idx.length; j++) {
      const c = idx[j];
      if (c < 0 || f32(dist[j]) >= disconnectionDistance) continue;
      const val = !bipartite && c === i ? 0 : membership(dist[j], rho, sigma);
      if (dropZeros && val === 0) continue;
      rows[e] = i;
      cols[e] = c;
      vals[e] = val;
      e++;
    }
  }
  return { rows: rows.subarray(0, e), cols: cols.subarray(0, e), vals: vals.subarray(0, e) };
}

function membership(distance: number, rho: number, sigma: number): number {
  const d = f32(f32(distance) - rho);
  return d <= 0 || sigma === 0 ? 1 : f32(Math.exp(-f32(d / sigma)));
}

/**
 * Fuzzy set union / intersection of the directed graph P with its transpose:
 *   mix = 1: P + Pᵀ - P∘Pᵀ
 *   mix = 0: P∘Pᵀ
 *   else:    mix * (P + Pᵀ - P∘Pᵀ) + (1 - mix) * P∘Pᵀ
 * in float32, as scipy.sparse does on umap-learn's float32 matrices.
 * Duplicate (i, j) entries are summed first, as scipy does.
 * Output is sorted by (row, col) with zeros removed.
 */
function fuzzySetOperation(
  T: Csr,
  n: number,
  mixRatio: number
): { rows: Uint32Array; cols: Uint32Array; vals: Float32Array } {
  const P = transposeCsr(T, n);

  // Count, then fill, so the cached graph keeps exactly its live edges.
  // Growing JS arrays for rows, columns and weights before making typed
  // copies can exhaust the heap even when the graph itself fits comfortably.
  const count = mergeRows(P, T, mixRatio);
  const result = {
    rows: new Uint32Array(count),
    cols: new Uint32Array(count),
    vals: new Float32Array(count),
  };
  mergeRows(P, T, mixRatio, result);
  return result;
}

function mergeRows(P: Csr, T: Csr, mixRatio: number, out?: Omit<FuzzyGraph, 'nVertices'>): number {
  const n = P.indptr.length - 1;
  let count = 0;
  for (let i = 0; i < n; i++) {
    let a = P.indptr[i];
    const aEnd = P.indptr[i + 1];
    let b = T.indptr[i];
    const bEnd = T.indptr[i + 1];
    while (a < aEnd || b < bEnd) {
      const ca = a < aEnd ? P.indices[a] : Infinity;
      const cb = b < bEnd ? T.indices[b] : Infinity;
      let p = 0;
      let q = 0;
      let c: number;
      if (ca === cb) {
        c = ca;
        p = P.data[a++];
        q = T.data[b++];
      } else if (ca < cb) {
        c = ca;
        p = P.data[a++];
      } else {
        c = cb;
        q = T.data[b++];
      }
      const prod = f32(p * q);
      let val: number;
      if (mixRatio === 1) {
        val = f32(f32(p + q) - prod);
      } else if (mixRatio === 0) {
        val = prod;
      } else {
        const union = f32(f32(p + q) - prod);
        val = f32(f32(mixRatio * union) + f32((1 - mixRatio) * prod));
      }
      if (val !== 0) {
        if (out) {
          out.rows[count] = i;
          out.cols[count] = c;
          out.vals[count] = val;
        }
        count++;
      }
    }
  }
  return count;
}

interface Csr {
  indptr: Uint32Array;
  indices: Uint32Array;
  data: Float32Array;
}

/**
 * Form the transpose of the membership matrix directly. Counting by
 * destination and scattering in source order produces sorted rows in
 * linear time, even for large k. The final set operation is symmetric.
 */
function transposedMemberships(
  knnIndices: Matrix,
  knnDistances: Matrix,
  sigmas: Float32Array,
  rhos: Float32Array,
  disconnectionDistance: number
): Csr {
  const n = knnIndices.length;
  const indptr = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) {
    const idx = rowAt(knnIndices, i);
    for (let j = 0; j < idx.length; j++) {
      const c = idx[j];
      if (c >= 0 && c !== i) indptr[c + 1]++;
    }
  }
  for (let i = 0; i < n; i++) indptr[i + 1] += indptr[i];
  const indices = new Uint32Array(indptr[n]);
  const data = new Float32Array(indptr[n]);
  // Use indptr as write cursors. Each row start advances to its end.
  for (let i = 0; i < n; i++) {
    const idx = rowAt(knnIndices, i);
    const dist = rowAt(knnDistances, i);
    for (let j = 0; j < idx.length; j++) {
      const c = idx[j];
      if (c < 0 || c === i) continue;
      const pos = indptr[c]++;
      indices[pos] = i;
      if (f32(dist[j]) < disconnectionDistance) data[pos] = membership(dist[j], rhos[i], sigmas[i]);
    }
  }

  // Restore row starts while dropping zeros and summing duplicates in place.
  let size = 0;
  let e = 0;
  for (let i = 0; i < n; i++) {
    const end = indptr[i];
    const start = size;
    indptr[i] = start;
    for (; e < end; e++) {
      if (data[e] === 0) continue;
      if (size > start && indices[size - 1] === indices[e]) {
        data[size - 1] += data[e];
      } else {
        indices[size] = indices[e];
        data[size++] = data[e];
      }
    }
  }
  indptr[n] = size;
  return { indptr, indices: indices.subarray(0, size), data: data.subarray(0, size) };
}

/** Transpose of a square CSR matrix; rows of the result stay column-sorted. */
function transposeCsr(A: Csr, n: number): Csr {
  const nnz = A.indices.length;
  const indptr = new Uint32Array(n + 1);
  for (let e = 0; e < nnz; e++) indptr[A.indices[e] + 1]++;
  for (let i = 0; i < n; i++) indptr[i + 1] += indptr[i];
  const indices = new Uint32Array(nnz);
  const data = new Float32Array(nnz);
  for (let r = 0; r < n; r++) {
    for (let e = A.indptr[r]; e < A.indptr[r + 1]; e++) {
      const dst = indptr[A.indices[e]]++;
      indices[dst] = r;
      data[dst] = A.data[e];
    }
  }
  // The write cursors are now row ends. Shift them back into row starts.
  indptr.copyWithin(1, 0, n);
  indptr[0] = 0;
  return { indptr, indices, data };
}
