import type { FuzzyGraph } from './fuzzy-set.js';
import { metricDistance } from './metric.js';
import type { UMAPMetric } from './metric.js';

type SpectralInput = ArrayLike<ArrayLike<number>> | { data: Float32Array; dim: number };

// Bound the dense centroid affinity matrix to 8 MiB and cap the quadratic
// nearest-component scan. Beyond this limit, separate components on a grid.
const MAX_SPECTRAL_COMPONENTS = 1024;

/**
 * Spectral initialization of the low-dimensional embedding, following
 * umap-learn 0.6.1's default path (`spectral_layout` → `noisy_scale_coords` →
 * per-axis rescale to [0, 10] in `simplicial_set_embedding`).
 *
 * Connected graph (`_spectral_layout`): the eigenvectors of the normalized
 * Laplacian `L = I - D^-1/2 W D^-1/2` for the 2nd..(nComponents+1)th smallest
 * eigenvalues. umap-learn uses ARPACK (`eigsh`); there is no sparse
 * eigensolver in the browser, so this uses an exact dense eigensolver for
 * small graphs and Chebyshev-filtered subspace iteration with Rayleigh-Ritz
 * for larger ones. Eigenvector signs are fixed deterministically
 * (largest-magnitude entry positive); ARPACK's are arbitrary.
 *
 * Disconnected graph (`multi_component_layout`): each connected component is
 * laid out on its own and placed around a meta-layout of the components —
 * the spectral embedding of the component centroids when there are more than
 * 2 × nComponents components (`component_layout`), otherwise ± unit vectors.
 * Above 1024 components, a shuffled grid replaces the dense centroid layout.
 * Components too small for a spectral layout get uniform random positions.
 *
 * Falls back to uniform(-10, 10) when there are fewer points than
 * nComponents + 1, as umap-learn does.
 *
 * @param graph       - Symmetric fuzzy graph (both edge directions present).
 * @param n           - Number of vertices.
 * @param nComponents - Embedding dimension.
 * @param rng         - Uniform [0, 1) generator.
 * @param data        - The input rows; used only for the component meta-layout.
 *   Without it the meta-layout is random, as in umap-learn when `data` is None.
 * @param metric      - Input metric, for the distances between component
 *   centroids in the meta-layout (default `'euclidean'`).
 * @param signal      - Checked whenever the solver yields to the event loop
 *   (about every 50 ms); the promise then rejects with `signal.reason`.
 */
export async function spectralInit(
  graph: FuzzyGraph,
  n: number,
  nComponents: number,
  rng: () => number,
  data?: SpectralInput | null,
  metric: UMAPMetric = 'euclidean',
  signal?: AbortSignal
): Promise<Float32Array> {
  const coords = await spectralLayout(graph, n, nComponents, rng, data ?? null, metric, signal);
  return scaleToBox(coords, n, nComponents, rng);
}

/** Milliseconds of work between two yields to the event loop. */
const CHUNK_MS = 50;

/**
 * Time-based yielding, as in the CPU k-NN: `if (pacer.due()) await pacer.pause()`
 * between synchronous pieces of work. It never affects the result.
 */
class Pacer {
  private _last = performance.now();
  constructor(private readonly _signal?: AbortSignal) {}

  due(): boolean {
    return performance.now() - this._last >= CHUNK_MS;
  }

  async pause(): Promise<void> {
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    this._signal?.throwIfAborted();
    this._last = performance.now();
  }
}

/**
 * `noisy_scale_coords(max_coord=10, noise=1e-4)` followed by the per-axis
 * rescale to [0, 10] that umap-learn applies before optimizing.
 */
function scaleToBox(coords: Float64Array, n: number, dim: number, rng: () => number): Float32Array {
  const randn = gaussian(rng);
  let maxAbs = 0;
  for (let i = 0; i < coords.length; i++) maxAbs = Math.max(maxAbs, Math.abs(coords[i]));
  const expansion = maxAbs > 0 ? 10 / maxAbs : 1;
  const out = new Float32Array(n * dim);
  for (let i = 0; i < out.length; i++) {
    out[i] = Math.fround(Math.fround(coords[i] * expansion) + Math.fround(randn() * 1e-4));
  }
  for (let d = 0; d < dim; d++) {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < n; i++) {
      lo = Math.min(lo, out[i * dim + d]);
      hi = Math.max(hi, out[i * dim + d]);
    }
    const span = hi - lo === 0 ? 1 : hi - lo;
    for (let i = 0; i < n; i++) out[i * dim + d] = (10 * (out[i * dim + d] - lo)) / span;
  }
  return out;
}

/**
 * umap-learn's `_spectral_layout`: n × dim coordinates, row-major.
 *
 * @internal
 */
export async function spectralLayout(
  graph: FuzzyGraph,
  n: number,
  dim: number,
  rng: () => number,
  data: SpectralInput | null,
  metric: UMAPMetric = 'euclidean',
  signal?: AbortSignal
): Promise<Float64Array> {
  const pacer = new Pacer(signal);
  const { count, labels } = connectedComponents(graph, n);
  // Fuzzy graphs are row-sorted; build the row boundaries once. The rare
  // unsorted input still works via a stable counting sort.
  const offsets = new Uint32Array(n + 1);
  let sorted = true;
  for (let e = 0; e < graph.rows.length; e++) {
    const row = graph.rows[e];
    offsets[row + 1]++;
    if (e > 0 && row < graph.rows[e - 1]) sorted = false;
  }
  for (let i = 0; i < n; i++) offsets[i + 1] += offsets[i];
  let { cols, vals } = graph;
  if (!sorted) {
    const fill = offsets.slice();
    cols = new Uint32Array(cols.length);
    vals = new Float32Array(vals.length);
    for (let e = 0; e < graph.rows.length; e++) {
      const dst = fill[graph.rows[e]]++;
      cols[dst] = graph.cols[e];
      vals[dst] = graph.vals[e];
    }
  }
  const csr = { offsets, cols, vals };
  if (count > 1) return multiComponentLayout(csr, n, count, labels, dim, rng, data, metric, pacer);
  return connectedSpectralLayout(csr, n, dim, rng, pacer);
}

/** Uniform(-10, 10), umap-learn's fallback when spectral init is impossible. */
function uniformBox(n: number, dim: number, rng: () => number): Float64Array {
  const out = new Float64Array(n * dim);
  for (let i = 0; i < out.length; i++) out[i] = -10 + 20 * rng();
  return out;
}

/**
 * One step of a Chebyshev recurrence, `y ← scale · (A x − shift · x) − carry · y`,
 * on vectors stored interleaved (`x[i * width + j]` is entry i of vector j).
 */
type FilterStep = (
  x: Float64Array,
  y: Float64Array,
  scale: number,
  shift: number,
  carry: number
) => void;

interface Adjacency {
  offsets: Uint32Array;
  cols: Uint32Array;
  vals: Float32Array;
}

/** Eigenvector layout of a connected graph, or one of its components. */
async function connectedSpectralLayout(
  graph: Adjacency,
  n: number,
  dim: number,
  rng: () => number,
  pacer: Pacer,
  ids?: Uint32Array,
  local?: Uint32Array
): Promise<Float64Array> {
  if (n < dim + 1) return uniformBox(n, dim, rng);

  // Convert just this component to local vertex ids. Only the column
  // indices need remapping, and a single connected graph can reuse them.
  const offsets = ids ? new Uint32Array(n + 1) : graph.offsets;
  const trivial = new Float64Array(n);
  const invSqrt = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const row = ids ? ids[i] : i;
    const start = graph.offsets[row];
    const end = graph.offsets[row + 1];
    if (ids) offsets[i + 1] = offsets[i] + end - start;
    let degree = 0;
    for (let e = start; e < end; e++) degree += graph.vals[e];
    trivial[i] = Math.sqrt(degree);
    invSqrt[i] = 1 / trivial[i];
  }
  const cols = local ? new Uint32Array(offsets[n]) : graph.cols;
  const w = new Float64Array(offsets[n]);
  for (let i = 0; i < n; i++) {
    const row = ids ? ids[i] : i;
    let dst = offsets[i];
    for (let e = graph.offsets[row]; e < graph.offsets[row + 1]; e++) {
      if (local) cols[dst] = local[graph.cols[e]];
      w[dst] = graph.vals[e] * invSqrt[i] * invSqrt[cols[dst]];
      dst++;
    }
  }

  // A = D^-1/2 W D^-1/2; the smallest eigenvalues of L = I - A are its largest.
  const matvec = (x: Float64Array, y: Float64Array) => {
    for (let r = 0; r < n; r++) {
      let sum = 0;
      const end = offsets[r + 1];
      for (let e = offsets[r]; e < end; e++) sum += w[e] * x[cols[e]];
      y[r] = sum;
    }
  };

  // Six vectors per pass over the graph: filtering is mostly waiting for
  // memory, and the usual 2D embedding has six trial vectors.
  const step6: FilterStep = (x, y, scale, shift, carry) => {
    for (let r = 0, o = 0; r < n; r++, o += 6) {
      let s0 = -shift * x[o];
      let s1 = -shift * x[o + 1];
      let s2 = -shift * x[o + 2];
      let s3 = -shift * x[o + 3];
      let s4 = -shift * x[o + 4];
      let s5 = -shift * x[o + 5];
      const end = offsets[r + 1];
      for (let e = offsets[r]; e < end; e++) {
        const j = cols[e] * 6;
        const v = w[e];
        s0 += v * x[j];
        s1 += v * x[j + 1];
        s2 += v * x[j + 2];
        s3 += v * x[j + 3];
        s4 += v * x[j + 4];
        s5 += v * x[j + 5];
      }
      y[o] = scale * s0 - carry * y[o];
      y[o + 1] = scale * s1 - carry * y[o + 1];
      y[o + 2] = scale * s2 - carry * y[o + 2];
      y[o + 3] = scale * s3 - carry * y[o + 3];
      y[o + 4] = scale * s4 - carry * y[o + 4];
      y[o + 5] = scale * s5 - carry * y[o + 5];
    }
  };
  const dense = () => {
    const M = new Float64Array(n * n);
    for (let r = 0; r < n; r++) {
      for (let e = offsets[r]; e < offsets[r + 1]; e++) M[r * n + cols[e]] += w[e];
    }
    return M;
  };
  const op = {
    n,
    matvec,
    step6,
    dense,
    denseMax: GRAPH_DENSE_MAX,
    tolScale: n <= SMALL_GRAPH ? SMALL_TOL_SCALE : 1,
  };
  const vecs = await nonTrivialEigenvectors(op, dim, trivial, rng, pacer);
  if (!vecs) return uniformBox(n, dim, rng);

  const out = new Float64Array(n * dim);
  for (let d = 0; d < dim; d++) {
    signFlip(vecs[d]);
    for (let i = 0; i < n; i++) out[i * dim + d] = vecs[d][i];
  }
  return out;
}

/** umap-learn's `multi_component_layout`. */
async function multiComponentLayout(
  graph: Adjacency,
  n: number,
  count: number,
  labels: Int32Array,
  dim: number,
  rng: () => number,
  data: SpectralInput | null,
  metric: UMAPMetric,
  pacer: Pacer
): Promise<Float64Array> {
  let meta: Float64Array;
  if (count > 2 * dim || count > MAX_SPECTRAL_COMPONENTS) {
    meta = await componentLayout(data, count, labels, dim, rng, metric, pacer);
  } else {
    // ± unit vectors: k = ceil(count / 2) axes, then their negatives.
    const k = Math.ceil(count / 2);
    meta = new Float64Array(count * dim);
    for (let c = 0; c < count; c++) meta[c * dim + (c % k)] = c < k ? 1 : -1;
  }

  // Bucket only vertex ids. Edges stay in the original graph and are
  // visited via row offsets when a component actually needs a solve.
  const starts = new Uint32Array(count + 1);
  const local = new Uint32Array(n);
  const members = new Uint32Array(n);
  for (let i = 0; i < n; i++) local[i] = starts[labels[i] + 1]++;
  for (let c = 0; c < count; c++) starts[c + 1] += starts[c];
  for (let i = 0; i < n; i++) members[starts[labels[i]] + local[i]] = i;

  const out = new Float64Array(n * dim);
  for (let label = 0; label < count; label++) {
    if (pacer.due()) await pacer.pause();
    // Half the distance to the nearest other component's meta position.
    // Grid cells are one unit apart, so no all-pairs scan is needed.
    const grid = count > MAX_SPECTRAL_COMPONENTS;
    let nearest = grid ? 1 : Infinity;
    for (let o = 0; !grid && o < count; o++) {
      let d2 = 0;
      for (let d = 0; d < dim; d++) {
        const diff = meta[label * dim + d] - meta[o * dim + d];
        d2 += diff * diff;
      }
      if (d2 > 0) nearest = Math.min(nearest, Math.sqrt(d2));
    }
    const dataRange = Number.isFinite(nearest) ? nearest / 2 : 1;

    const size = starts[label + 1] - starts[label];
    if (size < 2 * dim || size <= dim + 1) {
      for (let t = starts[label]; t < starts[label + 1]; t++) {
        const i = members[t];
        for (let d = 0; d < dim; d++) {
          out[i * dim + d] = -dataRange + 2 * dataRange * rng() + meta[label * dim + d];
        }
      }
    } else {
      const ids = members.subarray(starts[label], starts[label + 1]);
      const sub = await connectedSpectralLayout(graph, size, dim, rng, pacer, ids, local);
      let maxAbs = 0;
      for (let t = 0; t < sub.length; t++) maxAbs = Math.max(maxAbs, Math.abs(sub[t]));
      const expansion = maxAbs > 0 ? dataRange / maxAbs : 1;
      ids.forEach((i, li) => {
        for (let d = 0; d < dim; d++) {
          out[i * dim + d] = sub[li * dim + d] * expansion + meta[label * dim + d];
        }
      });
    }
  }
  return out;
}

/**
 * umap-learn's `component_layout`: a spectral embedding (sklearn
 * `SpectralEmbedding`, affinity `exp(-d²)`) of the component centroids (the
 * mean of each component's rows, whatever the metric), with `d` the input
 * metric between centroids, divided by its largest entry. `count × dim`,
 * row-major.
 *
 * @internal
 */
export async function componentLayout(
  data: SpectralInput | null,
  count: number,
  labels: Int32Array,
  dim: number,
  rng: () => number,
  metric: UMAPMetric,
  pacer = new Pacer()
): Promise<Float64Array> {
  const out = new Float64Array(count * dim);
  if (count > MAX_SPECTRAL_COMPONENTS) {
    // Randomly assign components to disjoint cells, avoiding a dependence
    // on input order. This needs O(count * dim) time and space.
    const side = Math.ceil(count ** (1 / dim));
    const cells = new Uint32Array(count);
    for (let c = 0; c < count; c++) {
      const j = Math.floor(rng() * (c + 1));
      cells[c] = cells[j];
      cells[j] = c;
    }
    for (let c = 0; c < count; c++) {
      let cell = cells[c];
      for (let d = 0; d < dim; d++) {
        out[c * dim + d] = cell % side;
        cell = Math.floor(cell / side);
      }
    }
    return out;
  }
  if (!data) {
    for (let i = 0; i < out.length; i++) out[i] = rng() * 10;
    return out;
  }

  const flat = 'data' in data;
  const nFeatures = flat ? data.dim : data[0].length;
  const centroids = new Float64Array(count * nFeatures);
  const sizes = new Float64Array(count);
  for (let i = 0; i < labels.length; i++) {
    const c = labels[i];
    sizes[c]++;
    const row = flat ? data.data : data[i];
    const offset = flat ? i * nFeatures : 0;
    for (let f = 0; f < nFeatures; f++) centroids[c * nFeatures + f] += row[offset + f];
  }
  for (let c = 0; c < count; c++) {
    for (let f = 0; f < nFeatures; f++) centroids[c * nFeatures + f] /= sizes[c];
  }

  // Affinity exp(-d²); the Laplacian ignores the diagonal (scipy csgraph).
  const W = new Float64Array(count * count);
  for (let a = 0; a < count; a++) {
    for (let b = a + 1; b < count; b++) {
      let d2 = 0;
      if (metric === 'euclidean') {
        for (let f = 0; f < nFeatures; f++) {
          const diff = centroids[a * nFeatures + f] - centroids[b * nFeatures + f];
          d2 += diff * diff;
        }
      } else {
        const d = metricDistance(
          centroids.subarray(a * nFeatures, (a + 1) * nFeatures),
          centroids.subarray(b * nFeatures, (b + 1) * nFeatures),
          metric
        );
        d2 = d * d;
      }
      W[a * count + b] = W[b * count + a] = Math.exp(-d2);
    }
  }
  const dd = new Float64Array(count);
  for (let a = 0; a < count; a++) {
    let s = 0;
    for (let b = 0; b < count; b++) s += W[a * count + b];
    dd[a] = s > 0 ? Math.sqrt(s) : 1;
  }
  const A = W; // Normalize the affinity matrix in place.
  for (let a = 0; a < count; a++) {
    for (let b = 0; b < count; b++) A[a * count + b] = W[a * count + b] / (dd[a] * dd[b]);
  }
  const matvec = (x: Float64Array, y: Float64Array) => {
    for (let a = 0; a < count; a++) {
      let s = 0;
      for (let b = 0; b < count; b++) s += A[a * count + b] * x[b];
      y[a] = s;
    }
  };

  const op = {
    n: count,
    matvec,
    dense: () => A,
    denseMax: COMPONENT_DENSE_MAX,
    tolScale: COMPONENT_TOL_SCALE,
  };
  const vecs = await nonTrivialEigenvectors(op, dim, dd, rng, pacer);
  if (!vecs) {
    for (let i = 0; i < out.length; i++) out[i] = rng() * 10;
    return out;
  }
  // sklearn: embedding = eigenvector / dd, then a deterministic sign flip.
  for (let d = 0; d < dim; d++) {
    const v = vecs[d];
    for (let a = 0; a < count; a++) v[a] /= dd[a];
    signFlip(v);
    for (let a = 0; a < count; a++) out[a * dim + d] = v[a];
  }
  let max = -Infinity;
  for (let i = 0; i < out.length; i++) max = Math.max(max, out[i]);
  for (let i = 0; i < out.length; i++) out[i] /= max;
  return out;
}

/** Weakly connected components; labels numbered by first vertex, like scipy. */
function connectedComponents(graph: FuzzyGraph, n: number): { count: number; labels: Int32Array } {
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (let e = 0; e < graph.rows.length; e++) {
    const a = find(graph.rows[e]);
    const b = find(graph.cols[e]);
    if (a !== b) parent[Math.max(a, b)] = Math.min(a, b);
  }
  // Union always chose the smaller root, so any non-root can read the
  // already assigned label of its parent. Reuse the parent array in place.
  let count = 0;
  for (let i = 0; i < n; i++) parent[i] = parent[i] === i ? count++ : parent[parent[i]];
  return { count, labels: parent };
}

/** Make the entry of largest magnitude positive (sklearn's sign convention). */
function signFlip(v: Float64Array): void {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (Math.abs(v[i]) > Math.abs(v[best])) best = i;
  if (v[best] < 0) for (let i = 0; i < v.length; i++) v[i] = -v[i];
}

function gaussian(rng: () => number): () => number {
  return () => {
    let u = 0;
    while (u === 0) u = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
  };
}

// ─── Eigensolvers ─────────────────────────────────────────────────────────────

/**
 * Largest sparse graph solved with the dense eigensolver, whose sweeps cost
 * O(n³). The iterative solver is faster above it.
 */
const GRAPH_DENSE_MAX = 20;
/**
 * The same for the component meta-layout. It is solved once per layout, and
 * far-apart centroids give a (nearly) degenerate spectrum, which the dense
 * solver with `randomizeDegenerate` resolves exactly.
 */
const COMPONENT_DENSE_MAX = 200;

/**
 * Accepted residual ‖Av − θv‖ of a wanted unit eigenvector: EIG_TOL, or
 * EIG_REL_TOL times its Laplacian eigenvalue 1 − θ where that is smaller. The
 * error of an eigenvector is about its residual over the distance to the next
 * eigenvalue. On elongated manifolds the wanted eigenvalues and their
 * distances are themselves below 1e-4, so an absolute bound alone would accept
 * mixtures of eigenvectors (ARPACK's bound in umap-learn is relative too).
 */
const EIG_TOL = 1e-4;
const EIG_REL_TOL = 0.1;
/** Graphs up to this size get both bounds SMALL_TOL_SCALE times tighter, at little cost. */
const SMALL_GRAPH = 200;
const SMALL_TOL_SCALE = 1e-4;
/** The same factor for the component meta-layout, whose matrix is at most 1024². */
const COMPONENT_TOL_SCALE = 1e-2;

/** Chebyshev filter degree: its range, and the sum over all iterations. */
const MIN_DEGREE = 10;
const MAX_DEGREE = 80;
const MAX_TOTAL_DEGREE = 1000;
/** Largest amplification in one filter pass (natural log, 1e10): keeps rounding errors small. */
const MAX_LOG_GROWTH = 23;

/** A symmetric operator with spectrum in [-1, 1]. */
interface Operator {
  n: number;
  matvec: (x: Float64Array, y: Float64Array) => void;
  /**
   * Filter step on six interleaved vectors at once. Requires `trivial` to be
   * an exact eigenvector, as it is for a connected graph.
   */
  step6?: FilterStep;
  /** The full matrix, row-major. */
  dense: () => Float64Array;
  /** Use the dense eigensolver up to this size. */
  denseMax: number;
  /** Factor on the accepted residual. */
  tolScale: number;
}

/**
 * Unit eigenvectors for the `k` largest eigenvalues of the operator, excluding
 * the known top eigenvector `trivial`. Ordered by decreasing eigenvalue.
 * Returns null if the result is not finite.
 *
 * For n ≤ denseMax the full matrix from `dense()` is diagonalized and the
 * largest eigenvalue (the trivial one) dropped, which is what umap-learn does
 * with the k+1 smallest eigenpairs of L. Larger operators use
 * Chebyshev-filtered subspace iteration on the complement of `trivial`.
 */
async function nonTrivialEigenvectors(
  op: Operator,
  k: number,
  trivial: Float64Array,
  rng: () => number,
  pacer: Pacer
): Promise<Float64Array[] | null> {
  const { n } = op;
  let vecs: Float64Array[];
  if (n <= op.denseMax) {
    const { values, vectors } = jacobiEigen(op.dense(), n);
    const order = Array.from(values.keys()).sort((a, b) => values[b] - values[a]);
    const cols = order.map((c) => {
      const v = new Float64Array(n);
      for (let i = 0; i < n; i++) v[i] = vectors[i * n + c];
      return v;
    });
    randomizeDegenerate(
      cols,
      order.map((c) => values[c]),
      k + 1,
      rng
    );
    vecs = cols.slice(1, k + 1);
  } else {
    vecs = await chebyshevSubspace(op, k, trivial, rng, pacer);
  }
  for (const v of vecs) for (const x of v) if (!Number.isFinite(x)) return null;
  return vecs;
}

/**
 * Within each group of (numerically) equal eigenvalues the eigenvectors are
 * only defined up to rotation. ARPACK, started from a random vector, returns
 * a random basis of such an eigenspace; Jacobi returns an arbitrary but
 * structured one (e.g. coordinate vectors when A = 0, which happens in
 * `component_layout` when all component centroids are far apart). Rotate
 * each tied group that reaches into the first `upTo` vectors by a random
 * orthogonal matrix, so that, as in umap-learn, the selected vectors are a
 * random basis rather than coordinate axes. `cols` is sorted by `values`.
 */
function randomizeDegenerate(
  cols: Float64Array[],
  values: number[],
  upTo: number,
  rng: () => number
): void {
  const randn = gaussian(rng);
  const n = cols.length ? cols[0].length : 0;
  for (let start = 0; start < Math.min(upTo, cols.length);) {
    let end = start + 1;
    const scale = Math.max(1, Math.abs(values[start]));
    while (end < cols.length && Math.abs(values[end] - values[start]) <= 1e-10 * scale) end++;
    const m = end - start;
    if (m > 1) {
      // Random orthogonal m × m matrix: Gram-Schmidt on Gaussian columns.
      const Q: Float64Array[] = [];
      while (Q.length < m) {
        const q = Float64Array.from({ length: m }, () => randn());
        for (const p of Q) {
          const proj = dot(p, q);
          for (let i = 0; i < m; i++) q[i] -= proj * p[i];
        }
        const norm = Math.sqrt(dot(q, q));
        if (norm < 1e-8) continue;
        for (let i = 0; i < m; i++) q[i] /= norm;
        Q.push(q);
      }
      const rotated = Q.map((q) => {
        const v = new Float64Array(n);
        for (let i = 0; i < m; i++) {
          const c = cols[start + i];
          for (let t = 0; t < n; t++) v[t] += q[i] * c[t];
        }
        return v;
      });
      for (let i = 0; i < m; i++) cols[start + i] = rotated[i];
    }
    start = end;
  }
}

/**
 * Chebyshev-filtered subspace iteration with Rayleigh-Ritz (Zhou & Saad) for
 * the top `k` eigenpairs of P A P, P projecting out `trivial`. The filter
 * damps [-1, c], c the smallest Ritz value of the block, and amplifies the
 * wanted end. Its degree is what the current residuals and Ritz values call
 * for, under a limit that doubles from MIN_DEGREE to MAX_DEGREE, since the
 * first Ritz values are poor estimates. Stops when every wanted residual is
 * accepted (see EIG_TOL), or after MAX_TOTAL_DEGREE, returning the current
 * Ritz vectors.
 */
async function chebyshevSubspace(
  { n, matvec, step6, tolScale }: Operator,
  k: number,
  trivial: Float64Array,
  rng: () => number,
  pacer: Pacer
): Promise<Float64Array[]> {
  const p = Math.min(n - 1, Math.max(2 * k, k + 4, 6));
  const u0 = trivial.slice();
  normalize(u0);
  const randn = gaussian(rng);

  const project = (y: Float64Array) => {
    const proj = dot(u0, y);
    for (let i = 0; i < n; i++) y[i] -= proj * u0[i];
  };

  const op = (x: Float64Array, y: Float64Array) => {
    matvec(x, y);
    project(y);
  };
  const X: Float64Array[] = Array.from({ length: p }, () => {
    const v = new Float64Array(n);
    for (let i = 0; i < n; i++) v[i] = randn();
    return v;
  });
  orthonormalize(X, u0, randn);
  const tmp = new Float64Array(n);
  const step1: FilterStep = (x, y, scale, shift, carry) => {
    op(x, tmp);
    for (let i = 0; i < n; i++) y[i] = scale * (tmp[i] - shift * x[i]) - carry * y[i];
  };
  // Trial vectors filtered six at a time; the others one by one.
  const packed = step6 ? p - (p % 6) : 0;
  const width = packed > 0 ? 6 : 1;
  const work = [new Float64Array(n * width), new Float64Array(n * width)];
  const single = work.map((buffer) => buffer.subarray(0, n));

  let values = rayleighRitz(X, op, tmp);
  let limit = MIN_DEGREE;
  let total = 0;
  while (total < MAX_TOTAL_DEGREE) {
    if (pacer.due()) await pacer.pause();
    // Residuals of the wanted Ritz pairs, relative to what is accepted.
    let excess = 0;
    for (let j = 0; j < k; j++) {
      op(X[j], tmp);
      let r = 0;
      for (let i = 0; i < n; i++) {
        const diff = tmp[i] - values[j] * X[j][i];
        r += diff * diff;
      }
      const accept = tolScale * Math.min(EIG_TOL, EIG_REL_TOL * (1 - values[j]));
      // The floor is what float64 can reach.
      excess = Math.max(excess, Math.sqrt(r) / Math.max(accept, 1e-12));
    }
    // Written so that NaN (a failed solve) stops here too.
    if (!(excess > 1)) break;

    const cut = Math.max(-1 + 1e-6, Math.min(values[p - 1], 1 - 1e-6));
    // Outside the damped interval T_m grows like cosh(m · acosh x), x the
    // eigenvalue mapped so that [-1, cut] becomes [-1, 1].
    const growth = (value: number) => Math.acosh(Math.max(1, (2 * (value + 1)) / (cut + 1) - 1));
    // Bring the residual e² times below what is accepted.
    const wanted = (Math.log(excess) + 2) / growth(values[k - 1]);
    const degree = Math.floor(
      Math.min(Math.max(wanted, MIN_DEGREE), limit, Math.max(2, MAX_LOG_GROWTH / growth(1)))
    );
    for (let first = 0; first < packed; first += 6) {
      interleave(X, first, work[0]);
      const out = await chebyshevFilter(step6!, work, cut, degree, pacer);
      deinterleave(out, X, first);
    }
    for (let j = packed; j < p; j++) {
      single[0].set(X[j]);
      X[j].set(await chebyshevFilter(step1, single, cut, degree, pacer));
    }
    total += degree;
    limit = Math.min(MAX_DEGREE, 2 * limit);
    if (pacer.due()) await pacer.pause();
    orthonormalize(X, u0, randn);
    if (pacer.due()) await pacer.pause();
    values = rayleighRitz(X, op, tmp);
  }
  return X.slice(0, k);
}

/**
 * p_m(A) x, p_m the degree-m Chebyshev polynomial mapped to [-1, hi] and x the
 * content of the first buffer. Overwrites both and returns the one with the
 * result.
 */
async function chebyshevFilter(
  step: FilterStep,
  [x, work]: Float64Array[],
  hi: number,
  degree: number,
  pacer: Pacer
): Promise<Float64Array> {
  const e = (hi + 1) / 2;
  const c = (hi - 1) / 2;
  let prev = x;
  let cur = work;
  step(prev, cur, 1 / e, c, 0);
  for (let deg = 2; deg <= degree; deg++) {
    if (pacer.due()) await pacer.pause();
    step(cur, prev, 2 / e, c, 1);
    [prev, cur] = [cur, prev];
  }
  return cur;
}

/** Copy the six vectors X[first..first + 5] into `out`, interleaved. */
function interleave(X: Float64Array[], first: number, out: Float64Array): void {
  for (let j = 0; j < 6; j++) {
    const x = X[first + j];
    for (let i = 0; i < x.length; i++) out[i * 6 + j] = x[i];
  }
}

/** The inverse of `interleave`. */
function deinterleave(from: Float64Array, X: Float64Array[], first: number): void {
  for (let j = 0; j < 6; j++) {
    const x = X[first + j];
    for (let i = 0; i < x.length; i++) x[i] = from[i * 6 + j];
  }
}

/** Ritz vectors/values of the operator on span(X) (X orthonormal), descending. */
function rayleighRitz(
  X: Float64Array[],
  op: (x: Float64Array, y: Float64Array) => void,
  tmp: Float64Array
): number[] {
  const p = X.length;
  const H = new Float64Array(p * p);
  // Stream one AX column at a time instead of retaining p full vectors.
  for (let b = 0; b < p; b++) {
    op(X[b], tmp);
    for (let a = 0; a < p; a++) H[a * p + b] = dot(X[a], tmp);
  }
  for (let a = 0; a < p; a++) {
    for (let b = a + 1; b < p; b++) {
      H[a * p + b] = H[b * p + a] = (H[a * p + b] + H[b * p + a]) / 2;
    }
  }
  const { values, vectors } = jacobiEigen(H, p);
  const order = Array.from(values.keys()).sort((a, b) => values[b] - values[a]);
  // Rotate all p columns row by row; each row is independent.
  const row = new Float64Array(p);
  for (let i = 0; i < tmp.length; i++) {
    for (let a = 0; a < p; a++) row[a] = X[a][i];
    for (let j = 0; j < p; j++) {
      let sum = 0;
      const c = order[j];
      for (let a = 0; a < p; a++) sum += vectors[a * p + c] * row[a];
      X[j][i] = sum;
    }
  }
  return order.map((c) => values[c]);
}

/**
 * Modified Gram-Schmidt (two passes) against `u0` and each other. A vector
 * that collapses is replaced by a fresh random one.
 */
function orthonormalize(X: Float64Array[], u0: Float64Array, randn: () => number): void {
  for (let j = 0; j < X.length; j++) {
    for (let attempt = 0; attempt < 3; attempt++) {
      const v = X[j];
      const before = Math.sqrt(dot(v, v));
      for (let pass = 0; pass < 2; pass++) {
        let proj = dot(u0, v);
        for (let i = 0; i < v.length; i++) v[i] -= proj * u0[i];
        for (let q = 0; q < j; q++) {
          proj = dot(X[q], v);
          for (let i = 0; i < v.length; i++) v[i] -= proj * X[q][i];
        }
      }
      const norm = Math.sqrt(dot(v, v));
      if (norm > 1e-10 * before && norm > 0) {
        for (let i = 0; i < v.length; i++) v[i] /= norm;
        break;
      }
      for (let i = 0; i < v.length; i++) v[i] = randn();
    }
  }
}

/**
 * Cyclic Jacobi eigenvalue algorithm for a dense symmetric n × n matrix
 * (row-major). Returns eigenvalues and eigenvectors as the columns of
 * `vectors` (row-major n × n). The input is not modified.
 */
function jacobiEigen(M: Float64Array, n: number): { values: Float64Array; vectors: Float64Array } {
  const A = M.slice();
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;

  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    let total = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const v = A[i * n + j] * A[i * n + j];
        total += v;
        if (i !== j) off += v;
      }
    }
    if (off <= 1e-30 * Math.max(total, 1e-300)) break;

    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (apq === 0) continue;
        const app = A[p * n + p];
        const aqq = A[q * n + q];
        const theta = (aqq - app) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let r = 0; r < n; r++) {
          const arp = A[r * n + p];
          const arq = A[r * n + q];
          A[r * n + p] = c * arp - s * arq;
          A[r * n + q] = s * arp + c * arq;
        }
        for (let r = 0; r < n; r++) {
          const apr = A[p * n + r];
          const aqr = A[q * n + r];
          A[p * n + r] = c * apr - s * aqr;
          A[q * n + r] = s * apr + c * aqr;
        }
        for (let r = 0; r < n; r++) {
          const vrp = V[r * n + p];
          const vrq = V[r * n + q];
          V[r * n + p] = c * vrp - s * vrq;
          V[r * n + q] = s * vrp + c * vrq;
        }
      }
    }
  }
  const values = new Float64Array(n);
  for (let i = 0; i < n; i++) values[i] = A[i * n + i];
  return { values, vectors: V };
}

function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function normalize(v: Float64Array): void {
  const norm = Math.sqrt(dot(v, v));
  for (let i = 0; i < v.length; i++) v[i] /= norm;
}
