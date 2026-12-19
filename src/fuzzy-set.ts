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
 */
export function computeFuzzySimplicialSet(
  knnIndices: ArrayLike<number>[],
  knnDistances: ArrayLike<number>[],
  nNeighbors: number,
  setOpMixRatio = 1.0,
  localConnectivity = 1.0
): FuzzyGraph {
  const n = knnIndices.length;
  const { sigmas, rhos } = smoothKnnDist(knnDistances, nNeighbors, localConnectivity);
  const directed = computeMembershipStrengths(knnIndices, knnDistances, sigmas, rhos, false);
  const combined = fuzzySetOperation(directed, n, setOpMixRatio);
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
 * @returns FuzzyGraph where rows are new-point indices, cols are training-point indices
 */
export function computeTransformFuzzyWeights(
  knnIndices: ArrayLike<number>[],
  knnDistances: ArrayLike<number>[],
  nNeighbors: number,
  localConnectivity = 1.0
): FuzzyGraph {
  const { sigmas, rhos } = smoothKnnDist(
    knnDistances,
    nNeighbors,
    Math.max(0, localConnectivity - 1)
  );
  const g = computeMembershipStrengths(knnIndices, knnDistances, sigmas, rhos, true);
  return { ...dropZeros(g), nVertices: knnIndices.length };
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
  knnDistances: ArrayLike<number>[],
  k: number,
  localConnectivity = 1.0,
  nIter = 64,
  bandwidth = 1.0
): { sigmas: Float32Array; rhos: Float32Array } {
  const n = knnDistances.length;
  const sigmas = new Float32Array(n);
  const rhos = new Float32Array(n);
  const target = Math.log2(k) * bandwidth;

  // Global mean of the finite distances, used for the floor when rho == 0.
  let globalSum = 0;
  let globalCount = 0;
  for (let i = 0; i < n; i++) {
    const row = knnDistances[i];
    for (let j = 0; j < row.length; j++) {
      const d = f32(row[j]);
      if (Number.isFinite(d)) {
        globalSum += d;
        globalCount++;
      }
    }
  }
  const meanDistances = globalCount > 0 ? globalSum / globalCount : 0;

  const nonZero: number[] = [];
  for (let i = 0; i < n; i++) {
    const row = knnDistances[i];
    const width = row.length;

    nonZero.length = 0;
    let rowSum = 0;
    let rowCount = 0;
    for (let j = 0; j < width; j++) {
      const d = f32(row[j]);
      if (!Number.isFinite(d)) continue;
      rowSum += d;
      rowCount++;
      if (d > 0) nonZero.push(d);
    }

    let rho = 0;
    if (nonZero.length >= localConnectivity) {
      const index = Math.floor(localConnectivity);
      const interpolation = localConnectivity - index;
      if (index > 0) {
        rho = nonZero[index - 1];
        if (interpolation > SMOOTH_K_TOLERANCE) {
          rho = f32(rho + interpolation * f32(nonZero[index] - nonZero[index - 1]));
        }
      } else if (localConnectivity > 0) {
        rho = f32(interpolation * nonZero[0]);
      }
    } else if (nonZero.length > 0) {
      rho = Math.max(...nonZero);
    }
    rhos[i] = rho;

    let lo = 0;
    let hi = FLOAT32_MAX;
    let mid = 1;
    for (let it = 0; it < nIter; it++) {
      let psum = 0;
      for (let j = 1; j < width; j++) {
        const d = f32(f32(row[j]) - rho);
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

    let sigma = mid;
    const floor =
      MIN_K_DIST_SCALE * (rho > 0 ? (rowCount > 0 ? rowSum / rowCount : 0) : meanDistances);
    if (sigma < floor) sigma = floor;
    sigmas[i] = sigma;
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
  knnIndices: ArrayLike<number>[],
  knnDistances: ArrayLike<number>[],
  sigmas: Float32Array,
  rhos: Float32Array,
  bipartite: boolean
): { rows: Uint32Array; cols: Uint32Array; vals: Float32Array } {
  let total = 0;
  for (const row of knnIndices) total += row.length;
  const rows = new Uint32Array(total);
  const cols = new Uint32Array(total);
  const vals = new Float32Array(total);

  let e = 0;
  for (let i = 0; i < knnIndices.length; i++) {
    const idx = knnIndices[i];
    const dist = knnDistances[i];
    const rho = rhos[i];
    const sigma = sigmas[i];
    for (let j = 0; j < idx.length; j++) {
      const c = idx[j];
      if (c < 0) continue;
      let val: number;
      if (!bipartite && c === i) {
        val = 0;
      } else {
        const d = f32(f32(dist[j]) - rho);
        val = d <= 0 || sigma === 0 ? 1 : f32(Math.exp(-f32(d / sigma)));
      }
      rows[e] = i;
      cols[e] = c;
      vals[e] = val;
      e++;
    }
  }
  return { rows: rows.subarray(0, e), cols: cols.subarray(0, e), vals: vals.subarray(0, e) };
}

/** Remove zero-weight entries, keeping order. */
function dropZeros(g: { rows: Uint32Array; cols: Uint32Array; vals: Float32Array }): {
  rows: Uint32Array;
  cols: Uint32Array;
  vals: Float32Array;
} {
  let m = 0;
  for (let e = 0; e < g.vals.length; e++) if (g.vals[e] !== 0) m++;
  const rows = new Uint32Array(m);
  const cols = new Uint32Array(m);
  const vals = new Float32Array(m);
  let o = 0;
  for (let e = 0; e < g.vals.length; e++) {
    if (g.vals[e] === 0) continue;
    rows[o] = g.rows[e];
    cols[o] = g.cols[e];
    vals[o] = g.vals[e];
    o++;
  }
  return { rows, cols, vals };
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
  directed: { rows: Uint32Array; cols: Uint32Array; vals: Float32Array },
  n: number,
  mixRatio: number
): { rows: Uint32Array; cols: Uint32Array; vals: Float32Array } {
  const P = toCsr(dropZeros(directed), n);
  const T = transposeCsr(P, n);

  const outRows: number[] = [];
  const outCols: number[] = [];
  const outVals: number[] = [];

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
        outRows.push(i);
        outCols.push(c);
        outVals.push(val);
      }
    }
  }

  return {
    rows: new Uint32Array(outRows),
    cols: new Uint32Array(outCols),
    vals: new Float32Array(outVals),
  };
}

interface Csr {
  indptr: Uint32Array;
  indices: Uint32Array;
  data: Float32Array;
}

/** COO → CSR with sorted column indices and duplicates summed (float32). */
function toCsr(coo: { rows: Uint32Array; cols: Uint32Array; vals: Float32Array }, n: number): Csr {
  const m = coo.rows.length;
  const counts = new Uint32Array(n + 1);
  for (let e = 0; e < m; e++) counts[coo.rows[e] + 1]++;
  for (let i = 0; i < n; i++) counts[i + 1] += counts[i];
  const order = new Uint32Array(m);
  const fill = counts.slice(0, n);
  for (let e = 0; e < m; e++) order[fill[coo.rows[e]]++] = e;

  const indptr = new Uint32Array(n + 1);
  const indices: number[] = [];
  const data: number[] = [];
  for (let i = 0; i < n; i++) {
    const seg = Array.from(order.subarray(counts[i], counts[i + 1]));
    seg.sort((x, y) => coo.cols[x] - coo.cols[y]);
    for (const e of seg) {
      const c = coo.cols[e];
      if (indices.length > indptr[i] && indices[indices.length - 1] === c) {
        data[data.length - 1] = f32(data[data.length - 1] + coo.vals[e]);
      } else {
        indices.push(c);
        data.push(coo.vals[e]);
      }
    }
    indptr[i + 1] = indices.length;
  }
  return { indptr, indices: new Uint32Array(indices), data: new Float32Array(data) };
}

/** Transpose of a square CSR matrix; rows of the result stay column-sorted. */
function transposeCsr(A: Csr, n: number): Csr {
  const nnz = A.indices.length;
  const indptr = new Uint32Array(n + 1);
  for (let e = 0; e < nnz; e++) indptr[A.indices[e] + 1]++;
  for (let i = 0; i < n; i++) indptr[i + 1] += indptr[i];
  const fill = indptr.slice(0, n);
  const indices = new Uint32Array(nnz);
  const data = new Float32Array(nnz);
  for (let r = 0; r < n; r++) {
    for (let e = A.indptr[r]; e < A.indptr[r + 1]; e++) {
      const dst = fill[A.indices[e]]++;
      indices[dst] = r;
      data[dst] = A.data[e];
    }
  }
  return { indptr, indices, data };
}
