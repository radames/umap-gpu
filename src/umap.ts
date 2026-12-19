import { computeKNNWithIndex } from './hnsw-knn.js';
import type { HNSWSearchableIndex, KNNResult } from './hnsw-knn.js';
import { computeFuzzySimplicialSet, computeTransformFuzzyWeights } from './fuzzy-set.js';
import { GPUSgd } from './gpu/sgd.js';
import { cpuSgd, cpuSgdTransform } from './fallback/cpu-sgd.js';
import { isWebGPUAvailable } from './gpu/device.js';
import { makeRng } from './rng.js';
import { spectralInit } from './spectral-init.js';
import { normalizeInput } from './input.js';
import type { UMAPInput, VectorRows } from './input.js';
import type { FuzzyGraph } from './fuzzy-set.js';

export interface UMAPOptions {
  /** Embedding dimensionality (default: 2) */
  nComponents?: number;
  /**
   * Size of the local neighborhood, counting the point itself, as in
   * umap-learn: 15 means each point is linked to its 14 nearest other points
   * (default: 15).
   */
  nNeighbors?: number;
  /** Number of optimization epochs (default: auto based on dataset size) */
  nEpochs?: number;
  /** Minimum distance in the embedding (default: 0.1) */
  minDist?: number;
  /** Spread of the embedding (default: 1.0) */
  spread?: number;
  /** Initial SGD learning rate; must be >= 0 (default: 1.0) */
  learningRate?: number;
  /** Weight of the repulsive (negative-sample) steps; must be >= 0 (default: 1.0) */
  repulsionStrength?: number;
  /** Negative samples per positive edge sample; must be >= 0 (default: 5) */
  negativeSampleRate?: number;
  /**
   * Number of nearest neighbors assumed to be fully connected (membership 1);
   * may be fractional; must be >= 0 (default: 1.0)
   */
  localConnectivity?: number;
  /**
   * How the directed neighbor graphs are combined: 1 = fuzzy union,
   * 0 = fuzzy intersection, values between interpolate; must be in [0, 1]
   * (default: 1.0)
   */
  setOpMixRatio?: number;
  /** HNSW index parameters */
  hnsw?: { M?: number; efConstruction?: number; efSearch?: number };
  /** Enable timing instrumentation via console.time/timeEnd (default: false) */
  debug?: boolean;
  /** Random seed for reproducible results. When omitted, Math.random() is used. */
  seed?: number;
}

/**
 * Called after each completed SGD epoch (or every 10 epochs on the GPU path,
 * piggybacking on the existing GPU synchronisation point to avoid extra stalls).
 *
 * @param epoch   - Zero-based index of the epoch that just finished.
 * @param nEpochs - Total number of epochs.
 */
export type ProgressCallback = (epoch: number, nEpochs: number) => void;

/**
 * Fit UMAP to the given high-dimensional vectors and return a low-dimensional embedding.
 *
 * Pipeline:
 * 1. HNSW k-nearest neighbor search (O(n log n) via hnswlib-wasm)
 * 2. Fuzzy simplicial set construction (graph weights)
 * 3. SGD optimization (WebGPU accelerated, with CPU fallback)
 */
export async function fit(
  vectors: UMAPInput,
  opts: UMAPOptions = {},
  onProgress?: ProgressCallback
): Promise<Float32Array> {
  return new UMAP(opts).fit_transform(vectors, onProgress);
}

/**
 * Compute the a, b parameters for the UMAP curve 1/(1 + a*d^(2b)).
 *
 * Port of umap-learn's `find_ab_params`: a least-squares fit (Levenberg-
 * Marquardt, as scipy's `curve_fit`) of the curve to
 * `1` for d < minDist and `exp(-(d - minDist) / spread)` beyond, sampled at
 * 300 points over [0, 3 * spread]. The default (minDist 0.1, spread 1) uses
 * the values scipy finds, so it matches umap-learn exactly.
 */
export function findAB(
  minDist: number,
  spread: number
): { a: number; b: number } {
  if (spread === 1.0 && minDist === 0.1) {
    // find_ab_params(1.0, 0.1) from umap-learn 0.6.1 / scipy.
    return { a: 1.5769434605754993, b: 0.8950608781680347 };
  }
  return findABByFitting(minDist, spread);
}

/**
 * Fit a, b by minimising the squared error between 1/(1 + a*x^(2b)) and the
 * smooth-step target function defined by minDist and spread, using the
 * Levenberg-Marquardt (damped least-squares) algorithm, starting from
 * a = b = 1 like scipy's curve_fit.
 */
function findABByFitting(minDist: number, spread: number): { a: number; b: number } {
  // np.linspace(0, spread * 3, 300)
  const N = 300;
  const xv: number[] = [];
  const yv: number[] = [];
  for (let i = 0; i < N; i++) {
    const x = (i / (N - 1)) * spread * 3;
    xv.push(x);
    yv.push(x < minDist ? 1.0 : Math.exp(-(x - minDist) / spread));
  }

  let a = 1.0;
  let b = 1.0;
  let lambda = 1e-3;  // LM damping

  for (let iter = 0; iter < 500; iter++) {
    // Accumulate J^T r and J^T J for the 2×2 normal equations.
    let jta = 0, jtb = 0;
    let jtja = 0, jtjb = 0, jtjab = 0;
    let resNorm = 0;

    for (let k = 0; k < N; k++) {
      const x = xv[k];
      const xpow = Math.pow(x, 2 * b);
      const denom = 1.0 + a * xpow;
      const pred = 1.0 / denom;
      const res = pred - yv[k];
      resNorm += res * res;

      const denom2 = denom * denom;
      const ja = -xpow / denom2;
      const jb = x > 0 ? (-2.0 * Math.log(x) * a * xpow) / denom2 : 0.0;

      jta   += ja * res;
      jtb   += jb * res;
      jtja  += ja * ja;
      jtjb  += jb * jb;
      jtjab += ja * jb;
    }

    // Solve (J^T J + lambda * I) * delta = -J^T r
    const h11 = jtja + lambda;
    const h22 = jtjb + lambda;
    const h12 = jtjab;
    const det = h11 * h22 - h12 * h12;
    if (Math.abs(det) < 1e-20) break;

    const da = -(h22 * jta - h12 * jtb) / det;
    const db = -(h11 * jtb - h12 * jta) / det;

    const na = Math.max(1e-4, a + da);
    const nb = Math.max(1e-4, b + db);

    // Evaluate new residual to decide whether to accept the step.
    let newResNorm = 0;
    for (let k = 0; k < N; k++) {
      const xpow = Math.pow(xv[k], 2 * nb);
      const res = 1.0 / (1.0 + na * xpow) - yv[k];
      newResNorm += res * res;
    }

    if (newResNorm < resNorm) {
      a = na;
      b = nb;
      lambda = Math.max(1e-10, lambda / 10);
    } else {
      lambda = Math.min(1e10, lambda * 10);
    }

    if (Math.abs(da) < 1e-12 && Math.abs(db) < 1e-12) break;
  }

  return { a, b };
}

// ─── Stateful class API ───────────────────────────────────────────────────────

/**
 * Stateful UMAP model that supports separate fit / transform / fit_transform.
 *
 * Usage:
 * ```ts
 * const umap = new UMAP({ nNeighbors: 15, nComponents: 2 });
 *
 * // Train on high-dimensional data:
 * await umap.fit(trainVectors);
 * console.log(umap.embedding); // Float32Array [nTrain * nComponents]
 *
 * // Project new points into the same space:
 * const newEmbedding = await umap.transform(testVectors);
 *
 * // Or do both at once:
 * const embedding = await umap.fit_transform(vectors);
 * ```
 */
export class UMAP {
  private readonly _nComponents: number;
  private readonly _nNeighbors: number;
  private readonly _minDist: number;
  private readonly _spread: number;
  private readonly _nEpochs: number | undefined;
  private readonly _learningRate: number;
  private readonly _repulsionStrength: number;
  private readonly _negativeSampleRate: number;
  private readonly _localConnectivity: number;
  private readonly _setOpMixRatio: number;
  private readonly _hnswOpts: NonNullable<UMAPOptions['hnsw']>;
  private readonly _a: number;
  private readonly _b: number;
  private readonly _debug: boolean;
  private readonly _rng: () => number;

  /** The low-dimensional embedding produced by the last fit() call. */
  embedding: Float32Array | null = null;

  private _hnswIndex: HNSWSearchableIndex | null = null;
  private _nTrain = 0;
  /** Dimensionality of the training data, checked against transform() input. */
  private _dim = 0;
  /**
   * Neighbor count actually used by fit() (nNeighbors clamped to n - 1, self
   * included). transform() uses the same count, as umap-learn does.
   */
  private _k = 0;

  constructor(opts: UMAPOptions = {}) {
    this._nComponents = opts.nComponents ?? 2;
    this._nNeighbors = opts.nNeighbors ?? 15;
    this._minDist = opts.minDist ?? 0.1;
    this._spread = opts.spread ?? 1.0;
    this._nEpochs = opts.nEpochs;
    this._learningRate = opts.learningRate ?? 1.0;
    this._repulsionStrength = opts.repulsionStrength ?? 1.0;
    this._negativeSampleRate = opts.negativeSampleRate ?? 5;
    this._localConnectivity = opts.localConnectivity ?? 1.0;
    this._setOpMixRatio = opts.setOpMixRatio ?? 1.0;
    // Same constraints as umap-learn's parameter checks.
    if (!Number.isInteger(this._nComponents) || this._nComponents < 1) {
      throw new Error(`UMAP: nComponents must be a positive integer, got ${this._nComponents}`);
    }
    if (!Number.isInteger(this._nNeighbors) || this._nNeighbors < 2) {
      throw new Error(`UMAP: nNeighbors must be an integer >= 2, got ${this._nNeighbors}`);
    }
    if (this._nEpochs !== undefined && (!Number.isInteger(this._nEpochs) || this._nEpochs < 0)) {
      throw new Error(`UMAP: nEpochs must be a non-negative integer, got ${this._nEpochs}`);
    }
    if (!(this._spread > 0) || !Number.isFinite(this._spread)) {
      throw new Error(`UMAP: spread must be a positive number, got ${this._spread}`);
    }
    if (!(this._minDist >= 0) || this._minDist > this._spread) {
      throw new Error(
        `UMAP: minDist must be in [0, spread] (spread = ${this._spread}), got ${this._minDist}`
      );
    }
    const nonNegative = (name: string, v: number) => {
      if (!(v >= 0) || !Number.isFinite(v)) {
        throw new Error(`UMAP: ${name} must be a non-negative number, got ${v}`);
      }
    };
    nonNegative('learningRate', this._learningRate);
    nonNegative('repulsionStrength', this._repulsionStrength);
    nonNegative('negativeSampleRate', this._negativeSampleRate);
    nonNegative('localConnectivity', this._localConnectivity);
    if (!(this._setOpMixRatio >= 0 && this._setOpMixRatio <= 1)) {
      throw new Error(`UMAP: setOpMixRatio must be in [0, 1], got ${this._setOpMixRatio}`);
    }
    this._hnswOpts = opts.hnsw ?? {};
    this._debug = opts.debug ?? false;
    this._rng = makeRng(opts.seed);
    const { a, b } = findAB(this._minDist, this._spread);
    this._a = a;
    this._b = b;
  }

  /**
   * Train UMAP on `vectors`.
   * Stores the resulting embedding in `this.embedding` and retains the HNSW
   * index so that transform() can project new points later.
   * Returns `this` for chaining.
   */
  async fit(vectors: UMAPInput, onProgress?: ProgressCallback): Promise<this> {
    const { rows: data, n, dim } = normalizeInput(vectors, 'UMAP.fit()');
    if (n < 2) {
      throw new Error('UMAP.fit(): at least 2 points are required');
    }
    // umap-learn truncates n_neighbors to n - 1 when it exceeds the data size.
    // The count includes the point itself.
    const k = Math.min(this._nNeighbors, n - 1);
    const nEpochs = this._nEpochs ?? (n > 10_000 ? 200 : 500);
    const { M = 16, efConstruction = 200, efSearch = 50 } = this._hnswOpts;

    // 1. Build HNSW index and compute k-NN (index is kept for transform)
    if (this._debug) console.time('knn');
    const { knn, index } = await computeKNNWithIndex(data, k, {
      M, efConstruction, efSearch,
    });
    if (this._debug) console.timeEnd('knn');

    let result: Float32Array;
    try {
      result = await this._layout(knn, n, k, nEpochs, data, onProgress);
    } catch (err) {
      index.dispose?.();
      throw err;
    }

    // Commit the new model only once everything succeeded, so a failed refit
    // leaves the previous one usable.
    this._hnswIndex?.dispose?.();
    this._hnswIndex = index;
    this._nTrain = n;
    this._dim = dim;
    this._k = k;
    this.embedding = result;
    return this;
  }

  /**
   * Graph construction, initialization and SGD for fit(), following
   * umap-learn's `fuzzy_simplicial_set` and `simplicial_set_embedding`.
   */
  private async _layout(
    knn: KNNResult,
    n: number,
    k: number,
    nEpochs: number,
    data: VectorRows,
    onProgress?: ProgressCallback
  ): Promise<Float32Array> {
    // 2. Fuzzy simplicial set
    if (this._debug) console.time('fuzzy-set');
    const fullGraph = computeFuzzySimplicialSet(
      knn.indices, knn.distances, k, this._setOpMixRatio, this._localConnectivity
    );
    if (this._debug) console.timeEnd('fuzzy-set');

    // 3. Drop edges too weak to be sampled even once.
    const defaultEpochs = n <= 10_000 ? 500 : 200;
    const graph = pruneGraph(fullGraph, nEpochs > 10 ? nEpochs : defaultEpochs);
    const epochsPerSample = computeEpochsPerSample(graph.vals, nEpochs);

    // 4. Spectral initial embedding, scaled into [0, 10].
    if (this._debug) console.time('init');
    const embedding = spectralInit(graph, n, this._nComponents, this._rng, data);
    if (this._debug) console.timeEnd('init');
    if (nEpochs === 0 || graph.rows.length === 0) return embedding;

    // 5. SGD (GPU with CPU fallback)
    const sgdParams = {
      a: this._a,
      b: this._b,
      gamma: this._repulsionStrength,
      negativeSampleRate: this._negativeSampleRate,
      learningRate: this._learningRate,
    };
    if (this._debug) console.time('sgd');
    let result: Float32Array | null = null;
    if (isWebGPUAvailable()) {
      try {
        const gpu = new GPUSgd();
        await gpu.init();
        result = await gpu.optimize(
          embedding,
          new Uint32Array(graph.rows),
          new Uint32Array(graph.cols),
          epochsPerSample,
          n,
          this._nComponents,
          nEpochs,
          sgdParams,
          onProgress,
          this._rng
        );
      } catch (err) {
        console.warn('WebGPU SGD failed, falling back to CPU:', err);
      }
    }
    if (!result) {
      result = cpuSgd(
        embedding, graph, epochsPerSample, n, this._nComponents, nEpochs,
        sgdParams, onProgress, this._rng
      );
    }
    if (this._debug) console.timeEnd('sgd');

    return result;
  }

  /**
   * Project new (unseen) `vectors` into the embedding space learned by fit().
   * Must be called after fit().
   *
   * The training embedding is kept fixed; only the new-point positions are
   * optimised. Returns a Float32Array of shape [vectors.length × nComponents].
   *
   * @param normalize - When `true`, min-max normalise each dimension of the
   *   returned embedding to [0, 1].  The stored training embedding is never
   *   mutated.  Defaults to `false`.
   */
  async transform(vectors: UMAPInput, normalize = false): Promise<Float32Array> {
    if (!this.embedding) {
      throw new Error('UMAP.transform() must be called after fit()');
    }
    if (!this._hnswIndex) {
      throw new Error('UMAP.transform(): the model was disposed; call fit() again first');
    }

    const { rows: data, n: nNew } = normalizeInput(vectors, 'UMAP.transform()', this._dim);
    const k = this._k;
    const nc = this._nComponents;
    const train = this.embedding;
    // umap-learn: 100 epochs (30 above 10,000 new points), or nEpochs / 3.
    const nEpochs =
      this._nEpochs === undefined ? (nNew <= 10_000 ? 100 : 30) : Math.floor(this._nEpochs / 3);

    // 1. Find neighbors of new points inside the training set
    const knn = this._hnswIndex.searchKnn(data, k);

    // 2. Build bipartite fuzzy-weight graph (new → training, no symmetrization)
    const graph = computeTransformFuzzyWeights(
      knn.indices, knn.distances, k, this._localConnectivity
    );

    // 3. Initialize (umap-learn's init_graph_transform): a point with a
    //    weight-1 neighbor starts on it (the lowest such training index);
    //    otherwise at the weighted average of its training neighbors.
    const embeddingNew = new Float32Array(nNew * nc);
    const sums = new Float64Array(nNew * nc);
    const weightSums = new Float64Array(nNew);
    const exact = new Int32Array(nNew).fill(-1);
    for (let e = 0; e < graph.rows.length; e++) {
      const i = graph.rows[e];
      const j = graph.cols[e];
      const w = graph.vals[e];
      if (w === 1 && (exact[i] < 0 || j < exact[i])) exact[i] = j;
      weightSums[i] += w;
      for (let d = 0; d < nc; d++) sums[i * nc + d] += w * train[j * nc + d];
    }
    for (let i = 0; i < nNew; i++) {
      for (let d = 0; d < nc; d++) {
        if (exact[i] >= 0) {
          embeddingNew[i * nc + d] = train[exact[i] * nc + d];
        } else if (weightSums[i] > 0) {
          embeddingNew[i * nc + d] = sums[i * nc + d] / weightSums[i];
        } else {
          // No neighbor with nonzero weight. umap-learn returns NaN here;
          // place the point at the centre of the training embedding instead.
          let c = 0;
          for (let t = 0; t < this._nTrain; t++) c += train[t * nc + d];
          embeddingNew[i * nc + d] = c / this._nTrain;
        }
      }
    }
    if (nEpochs === 0) {
      return normalize ? normalizeEmbedding(embeddingNew, nNew, nc) : embeddingNew;
    }

    // 4. SGD: refine new-point positions (training embedding is fixed), at a
    //    quarter of the learning rate, as umap-learn does.
    const pruned = pruneGraph(graph, nEpochs);
    const epochsPerSample = computeEpochsPerSample(pruned.vals, nEpochs);
    const result = cpuSgdTransform(
      embeddingNew,
      train,
      pruned,
      epochsPerSample,
      nNew,
      this._nTrain,
      nc,
      nEpochs,
      {
        a: this._a,
        b: this._b,
        gamma: this._repulsionStrength,
        negativeSampleRate: this._negativeSampleRate,
        learningRate: this._learningRate / 4,
      },
      undefined,
      this._rng
    );
    return normalize ? normalizeEmbedding(result, nNew, this._nComponents) : result;
  }

  /**
   * Convenience method equivalent to `fit(vectors)` followed by
   * `transform(vectors)` — but more efficient because the training embedding
   * is returned directly without a second optimization pass.
   *
   * @param normalize - When `true`, min-max normalise each dimension of the
   *   returned embedding to [0, 1].  `this.embedding` is never mutated.
   *   Defaults to `false`.
   */
  async fit_transform(
    vectors: UMAPInput,
    onProgress?: ProgressCallback,
    normalize = false
  ): Promise<Float32Array> {
    await this.fit(vectors, onProgress);
    return normalize
      ? normalizeEmbedding(this.embedding!, this._nTrain, this._nComponents)
      : this.embedding!;
  }

  /**
   * Release the HNSW index held for transform(). The index lives in WASM
   * memory, which the garbage collector does not reclaim. `embedding` is kept;
   * transform() throws until fit() is called again.
   */
  dispose(): void {
    this._hnswIndex?.dispose?.();
    this._hnswIndex = null;
  }
}

// ─── Normalization ────────────────────────────────────────────────────────────

/**
 * Min-max normalise a flat row-major embedding array so that every dimension
 * independently falls in [0, 1].  Returns a new Float32Array; the input is
 * never mutated.  Dimensions that are constant across all points are mapped to 0.
 */
function normalizeEmbedding(
  embedding: Float32Array,
  nPoints: number,
  nComponents: number
): Float32Array {
  const result = new Float32Array(embedding.length);
  for (let d = 0; d < nComponents; d++) {
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < nPoints; i++) {
      const v = embedding[i * nComponents + d];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const range = max - min;
    for (let i = 0; i < nPoints; i++) {
      result[i * nComponents + d] =
        range > 0 ? (embedding[i * nComponents + d] - min) / range : 0;
    }
  }
  return result;
}

// ─── Per-edge epoch schedule ──────────────────────────────────────────────────

/**
 * Remove edges whose weight is below `max / nEpochs` (they would be sampled
 * less than once), as umap-learn does before optimizing. Order is kept.
 *
 * @internal
 */
export function pruneGraph(graph: FuzzyGraph, nEpochs: number): FuzzyGraph {
  let max = -Infinity;
  for (let e = 0; e < graph.vals.length; e++) max = Math.max(max, graph.vals[e]);
  const threshold = Math.fround(max / nEpochs);
  let m = 0;
  for (let e = 0; e < graph.vals.length; e++) if (graph.vals[e] >= threshold) m++;
  const rows = new Uint32Array(m);
  const cols = new Uint32Array(m);
  const vals = new Float32Array(m);
  let o = 0;
  for (let e = 0; e < graph.vals.length; e++) {
    if (!(graph.vals[e] >= threshold)) continue;
    rows[o] = graph.rows[e];
    cols[o] = graph.cols[e];
    vals[o] = graph.vals[e];
    o++;
  }
  return { rows, cols, vals, nVertices: graph.nVertices };
}

/**
 * Per-edge sampling period, umap-learn's `make_epochs_per_sample`: an edge
 * of weight w is sampled every `max(w) / w` epochs; zero weights get -1
 * (never sampled).
 *
 * @internal
 */
export function computeEpochsPerSample(
  weights: Float32Array,
  nEpochs: number
): Float64Array {
  let maxWeight = -Infinity;
  for (let i = 0; i < weights.length; i++) {
    if (weights[i] > maxWeight) maxWeight = weights[i];
  }

  const result = new Float64Array(weights.length).fill(-1);
  const typedEpochs = Math.fround(nEpochs);
  for (let i = 0; i < weights.length; i++) {
    // float32 arithmetic, as numba does on umap-learn's float32 weights.
    const nSamples = Math.fround(typedEpochs * Math.fround(weights[i] / maxWeight));
    if (nSamples > 0) result[i] = nEpochs / nSamples;
  }
  return result;
}
