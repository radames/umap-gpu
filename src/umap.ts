import { computeKnn, flattenRows, refineOnGpu } from './knn.js';
import type { ActiveKnnAlgorithm, KnnLists, KnnAlgorithm, KnnSearch } from './knn.js';
import { computeFuzzyGraphFromKnn, smoothTrainingKnn } from './fuzzy-set.js';
import { CpuSgdRun } from './fallback/cpu-sgd.js';
import { makeRng } from './rng.js';
import { spectralInit } from './spectral-init.js';
import { normalizeInput } from './input.js';
import type { UMAPInput } from './input.js';
import type { FuzzyGraph, SmoothedKnn } from './fuzzy-set.js';
import { LayoutRun, resolveBackend } from './layout-run.js';
import type { EdgeSchedule, UMAPBackend } from './layout-run.js';
import { ResidentKnn } from './gpu/resident-knn.js';
import { buildGpuGraph, type GpuGraph } from './gpu/fuzzy-graph.js';
import { fallBackToCpu, getGPUDevice } from './gpu/device.js';
import { METRICS, isAngular } from './metric.js';
import type { UMAPMetric } from './metric.js';

/**
 * How the embedding is initialised before SGD:
 * - `'spectral'` — umap-learn's spectral layout (default);
 * - `'random'` — uniform random positions;
 * - a `Float32Array` of `n * nComponents` finite values (row-major) — your
 *   own starting positions. Like umap-learn, every initialisation is rescaled
 *   per axis into `[0, 10]` before optimizing.
 */
export type UMAPInit = 'spectral' | 'random' | Float32Array;

export interface UMAPOptions {
  /** Embedding dimensionality (default: 2) */
  nComponents?: number;
  /**
   * Size of the local neighborhood, counting the point itself, as in
   * umap-learn: 15 means each point is linked to its 14 nearest other points
   * (default: 15).
   */
  nNeighbors?: number;
  /**
   * Neighbor count (self included) the k-NN search computes, so that
   * `nNeighbors` can later be changed with `setParams()` anywhere up to this
   * value without searching again: the graph then uses the first `nNeighbors`
   * columns of the cached neighbor lists. Raising `nNeighbors` above it
   * triggers a new k-NN search. Values below `nNeighbors` are ignored
   * (default: `nNeighbors`).
   */
  maxNeighbors?: number;
  /**
   * Distance between input points for the k-NN search (default:
   * `'euclidean'`). See {@link UMAPMetric}. The embedding is always laid out
   * with Euclidean distances.
   */
  metric?: UMAPMetric;
  /**
   * Training neighbor search. 'auto' (default) uses approximate NN-descent
   * for large datasets. 'exact' compares every pair. transform() always
   * searches exactly.
   */
  knnAlgorithm?: KnnAlgorithm;
  /** Number of optimization epochs (default: auto based on dataset size) */
  nEpochs?: number;
  /** Minimum distance in the embedding (default: 0.1) */
  minDist?: number;
  /** Spread of the embedding (default: 1.0) */
  spread?: number;
  /** Initial SGD learning rate; must not be negative (default: 1.0) */
  learningRate?: number;
  /** Weight of the repulsive (negative-sample) steps; must not be negative (default: 1.0) */
  repulsionStrength?: number;
  /** Negative samples per positive edge sample; must not be negative (default: 5) */
  negativeSampleRate?: number;
  /**
   * Number of nearest neighbors assumed to be fully connected (membership 1);
   * may be fractional; must not be negative (default: 1.0)
   */
  localConnectivity?: number;
  /**
   * How the directed neighbor graphs are combined: 1 = fuzzy union,
   * 0 = fuzzy intersection, values between interpolate; must be in [0, 1]
   * (default: 1.0)
   */
  setOpMixRatio?: number;
  /** Initial embedding (default: `'spectral'`). See {@link UMAPInit}. */
  init?: UMAPInit;
  /**
   * Where the k-NN search and the SGD run (default: `'auto'`). See
   * {@link UMAPBackend}. The optimization in `transform()` always runs on the
   * CPU; its k-NN search follows this option.
   */
  backend?: UMAPBackend;
  /**
   * Where the fuzzy graph is built when the SGD runs on the GPU (default:
   * `'cpu'`). `'gpu'` builds it there, and keeps the neighbor lists of
   * {@link RefitOptions.neighbors} `'refine'` and `'reuse'` there too: this
   * makes re-fitting changing data faster. Its results are as good but not the
   * same: seeded embeddings differ from those of `'cpu'`.
   *
   * The CPU still builds the graph when the SGD runs on the CPU, for a layout
   * that starts from the spectral initialisation, when `localConnectivity` is
   * below 1e-5, and under `backend: 'auto'` when the GPU fails.
   */
  graphBackend?: 'cpu' | 'gpu';
  /** Enable timing instrumentation via console.time/timeEnd (default: false) */
  debug?: boolean;
  /** Random seed for reproducible results. When omitted, Math.random() is used. */
  seed?: number;
}

/**
 * Progress callback for `fit()` / `fit_transform()`. On the CPU path it is
 * called after every epoch; on the GPU path after every 10
 * submitted epochs and after the last one.
 *
 * Return `false` to stop optimizing early (the umap-js convention): the fit
 * then resolves normally with the embedding as it is at that point. Any other
 * return value (including `undefined`) continues.
 *
 * @param epoch   - Zero-based index of the last epoch processed on CPU or submitted to GPU.
 * @param nEpochs - Total number of epochs.
 */
export type ProgressCallback = (epoch: number, nEpochs: number) => void | boolean;

/**
 * How a call that passes new data to a fitted model may start from what the
 * model already holds. For data that changes a little between calls, such as
 * the frames of a video: row `i` must be the same item as row `i` of the
 * previous data. Every option falls back silently when the model has nothing
 * that fits, so the same call also serves the first fit.
 */
export interface RefitOptions {
  /**
   * Where the neighbor lists come from (default: `'search'`):
   * - `'search'` — search the new data, ignoring the previous lists;
   * - `'refine'` — start from the previous lists, measured again on the new
   *   data, and improve them with `refineRounds` rounds of NN-descent. Faster
   *   than a search on large data, but approximate: the result depends on
   *   the previous calls and differs from that of a fresh fit;
   * - `'reuse'` — keep each point's previous neighbors, with distances and
   *   order updated to the new data. Fastest, but the lists go stale as the
   *   data moves away from the last search or refinement.
   *
   * `'refine'` and `'reuse'` need previous data with the same number of
   * points and dimensions, the same `metric`, and lists of at least
   * `max(nNeighbors, maxNeighbors)` neighbors; otherwise the call searches.
   * They take precedence over `knnAlgorithm`.
   */
  neighbors?: 'search' | 'refine' | 'reuse';
  /**
   * NN-descent rounds of `neighbors: 'refine'`, a positive integer (default:
   * 1). More rounds find more of the true neighbors, at more cost.
   */
  refineRounds?: number;
  /**
   * `'previous'` starts the layout from the model's current embedding as it
   * is, without the rescale to `[0, 10]` that every `init` goes through.
   * Without a current embedding of the same number of points and components,
   * the `init` option of the model applies, as when this is omitted.
   */
  init?: 'previous';
}

/** Options for a single `fit()` / `fit_transform()` call. */
export interface FitOptions extends RefitOptions {
  /** See {@link ProgressCallback}. */
  onProgress?: ProgressCallback;
  /**
   * Cancels the fit. An aborted fit rejects with `signal.reason` (an
   * `AbortError` `DOMException` by default) and leaves the model exactly as it
   * was before the call. The signal is checked before the k-NN search, during
   * it on the CPU (about every 50 ms) and at GPU waits, after it, and between optimization
   * chunks (every epoch on the CPU, every 10 on the GPU); the CPU paths yield
   * to the event loop between checks so that an abort triggered from a timer
   * or UI event is seen.
   */
  signal?: AbortSignal;
}

/**
 * Fit UMAP to the given high-dimensional vectors and return a low-dimensional embedding.
 *
 * Pipeline:
 * 1. Training neighbor search (WebGPU, with CPU fallback)
 * 2. Fuzzy simplicial set construction (graph weights)
 * 3. Spectral initialisation
 * 4. SGD optimization (WebGPU accelerated, with CPU fallback)
 *
 * The third argument is either a progress callback or {@link FitOptions}.
 */
export async function fit(
  vectors: UMAPInput,
  opts: UMAPOptions = {},
  onProgress?: ProgressCallback | FitOptions
): Promise<Float32Array> {
  const model = new UMAP(opts);
  try {
    return await model.fit_transform(vectors, onProgress);
  } finally {
    // The model is discarded: release its cached stages now.
    model.dispose();
  }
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
export function findAB(minDist: number, spread: number): { a: number; b: number } {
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
  let lambda = 1e-3; // LM damping

  for (let iter = 0; iter < 500; iter++) {
    // Accumulate J^T r and J^T J for the 2×2 normal equations.
    let jta = 0,
      jtb = 0;
    let jtja = 0,
      jtjb = 0,
      jtjab = 0;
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

      jta += ja * res;
      jtb += jb * res;
      jtja += ja * ja;
      jtjb += jb * jb;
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

/** Options after defaults and validation. */
interface Params {
  nComponents: number;
  nNeighbors: number;
  maxNeighbors: number;
  metric: UMAPMetric;
  knnAlgorithm: KnnAlgorithm;
  seed: number | undefined;
  nEpochs: number | undefined;
  minDist: number;
  spread: number;
  learningRate: number;
  repulsionStrength: number;
  negativeSampleRate: number;
  localConnectivity: number;
  setOpMixRatio: number;
  init: UMAPInit;
  backend: UMAPBackend;
  graphBackend: 'cpu' | 'gpu';
  debug: boolean;
}

const BACKENDS: readonly UMAPBackend[] = ['auto', 'gpu', 'cpu'];

/** Apply defaults and umap-learn's parameter checks; throws on bad values. */
function resolveParams(opts: UMAPOptions): Params {
  const p: Params = {
    nComponents: opts.nComponents ?? 2,
    nNeighbors: opts.nNeighbors ?? 15,
    maxNeighbors: opts.maxNeighbors ?? 0,
    metric: opts.metric ?? 'euclidean',
    knnAlgorithm: opts.knnAlgorithm ?? 'auto',
    seed: opts.seed,
    nEpochs: opts.nEpochs,
    minDist: opts.minDist ?? 0.1,
    spread: opts.spread ?? 1.0,
    learningRate: opts.learningRate ?? 1.0,
    repulsionStrength: opts.repulsionStrength ?? 1.0,
    negativeSampleRate: opts.negativeSampleRate ?? 5,
    localConnectivity: opts.localConnectivity ?? 1.0,
    setOpMixRatio: opts.setOpMixRatio ?? 1.0,
    init: opts.init ?? 'spectral',
    backend: opts.backend ?? 'auto',
    graphBackend: opts.graphBackend ?? 'cpu',
    debug: opts.debug ?? false,
  };
  if (!Number.isInteger(p.nComponents) || p.nComponents < 1) {
    throw new Error(`UMAP: nComponents must be a positive integer, got ${p.nComponents}`);
  }
  if (!Number.isInteger(p.nNeighbors) || p.nNeighbors < 2) {
    throw new Error(`UMAP: nNeighbors must be an integer >= 2, got ${p.nNeighbors}`);
  }
  if (opts.maxNeighbors !== undefined) {
    if (!Number.isInteger(p.maxNeighbors) || p.maxNeighbors < 2) {
      throw new Error(`UMAP: maxNeighbors must be an integer >= 2, got ${p.maxNeighbors}`);
    }
  }
  p.maxNeighbors = Math.max(p.maxNeighbors, p.nNeighbors);
  if (p.nEpochs !== undefined && (!Number.isInteger(p.nEpochs) || p.nEpochs < 0)) {
    throw new Error(`UMAP: nEpochs must be a non-negative integer, got ${p.nEpochs}`);
  }
  if (!(p.spread > 0) || !Number.isFinite(p.spread)) {
    throw new Error(`UMAP: spread must be a positive number, got ${p.spread}`);
  }
  if (!(p.minDist >= 0) || p.minDist > p.spread) {
    throw new Error(
      `UMAP: minDist must be in [0, spread] (spread = ${p.spread}), got ${p.minDist}`
    );
  }
  const nonNegative = (name: string, v: number) => {
    if (!(v >= 0) || !Number.isFinite(v)) {
      throw new Error(`UMAP: ${name} must be a non-negative number, got ${v}`);
    }
  };
  nonNegative('learningRate', p.learningRate);
  nonNegative('repulsionStrength', p.repulsionStrength);
  nonNegative('negativeSampleRate', p.negativeSampleRate);
  nonNegative('localConnectivity', p.localConnectivity);
  if (!(p.setOpMixRatio >= 0 && p.setOpMixRatio <= 1)) {
    throw new Error(`UMAP: setOpMixRatio must be in [0, 1], got ${p.setOpMixRatio}`);
  }
  if (p.init instanceof Float32Array) {
    for (let i = 0; i < p.init.length; i++) {
      if (!Number.isFinite(p.init[i])) {
        throw new Error(`UMAP: init has a non-finite value at index ${i}`);
      }
    }
  } else if (p.init !== 'spectral' && p.init !== 'random') {
    throw new Error(
      `UMAP: init must be 'spectral', 'random' or a Float32Array, got ${String(p.init)}`
    );
  }
  if (!['auto', 'exact', 'nn-descent'].includes(p.knnAlgorithm)) {
    throw new Error(
      `UMAP: knnAlgorithm must be 'auto', 'exact' or 'nn-descent', got ${String(p.knnAlgorithm)}`
    );
  }
  if (!METRICS.includes(p.metric)) {
    throw new Error(
      `UMAP: metric must be 'euclidean', 'cosine', 'correlation' or 'manhattan', got ${String(p.metric)}`
    );
  }
  if (!BACKENDS.includes(p.backend)) {
    throw new Error(`UMAP: backend must be 'auto', 'gpu' or 'cpu', got ${String(p.backend)}`);
  }
  if (p.graphBackend !== 'cpu' && p.graphBackend !== 'gpu') {
    throw new Error(`UMAP: graphBackend must be 'cpu' or 'gpu', got ${String(p.graphBackend)}`);
  }
  return p;
}

/** Whether the options ask for the graph of `n` points to be built on the GPU. */
function wantsGpuGraph(p: Params, n: number): boolean {
  return (
    p.graphBackend === 'gpu' &&
    resolveBackend(p.backend, n) === 'gpu' &&
    p.nEpochs !== 0 &&
    // Two points have no edge: k is clamped to 1, the point itself.
    n > 2 &&
    // The CPU has a special case for rho = 0 between distinct points, which
    // needs localConnectivity = 0 (or a product that underflows).
    p.localConnectivity >= 1e-5
  );
}

/** Whether a layout computes the spectral initialisation, from a CPU graph. */
function startsSpectral(p: Params, warm: Float32Array | null): boolean {
  return !warm && p.init === 'spectral';
}

/** Every option the layout (initialisation + SGD) depends on, besides the graph. */
function layoutKey(p: Params): string {
  return JSON.stringify([
    p.nComponents,
    p.nEpochs ?? null,
    p.minDist,
    p.spread,
    p.learningRate,
    p.repulsionStrength,
    p.negativeSampleRate,
    p.backend,
  ]);
}

/**
 * Cached k-NN stage: a float32 copy of the training data (searched again by
 * `transform()`, by a wider k-NN and by a search with another metric) and its
 * neighbor lists. Only the data as given is kept: cosine and
 * correlation searches build their unit rows for each search.
 */
interface KnnStage {
  /** Row-major `n × dim` copy of the data. */
  data: Float32Array;
  /** Metric of the neighbor lists. */
  metric: UMAPMetric;
  algorithm: KnnAlgorithm;
  seed: number | undefined;
  n: number;
  dim: number;
  /** Neighbor count computed (self included, clamped to n - 1). */
  k: number;
  /** `knn.k` is `k`, or more after a refinement (see `refineWidth`). */
  knn: KnnLists | ResidentKnn;
  /** Refits since the last search whose lists were refined or reused. */
  refits: number;
}

/** Cached fuzzy-graph stage (unpruned: pruning depends on nEpochs). */
interface GraphStage {
  knn: KnnStage;
  /** Neighbor count used for the graph (nNeighbors clamped to n - 1). */
  k: number;
  localConnectivity: number;
  setOpMixRatio: number;
  /** `wantsGpuGraph` of the options; see `gpu` for what was built. */
  gpuWanted: boolean;
  /**
   * Per-point bandwidths. They depend on the fields above except
   * setOpMixRatio, so a graph that differs only in that reuses them.
   */
  smoothed: SmoothedKnn | null;
  /** The graph on the CPU. Null until something needs it if there is a `gpu`. */
  graph: FuzzyGraph | null;
  /** The graph on the GPU, if it was built there. */
  gpu: GpuGraph | null;
}

/** One layout run of the training embedding over a graph. */
interface LayoutStage {
  graph: GraphStage;
  key: string;
  params: Params;
  a: number;
  b: number;
  /** Starting positions (not mutated). */
  initial: Float32Array;
  run: LayoutRun;
  /** The run threw; the next step() starts a new one. */
  failed: boolean;
}

/** Epochs per GPU chunk in fit(): one progress call and abort check each. */
const GPU_FIT_CHUNK = 10;
/** How long the CPU optimizer in fit() and transform() runs before yielding to the event loop. */
const CPU_YIELD_MS = 16;

/**
 * Let the event loop run if the last yield, at `since`, is more than
 * CPU_YIELD_MS ago. Returns the time of the latest yield.
 */
async function yieldIfDue(since: number): Promise<number> {
  if (performance.now() - since <= CPU_YIELD_MS) return since;
  await new Promise<void>((resolve) => setTimeout(resolve, 0));
  return performance.now();
}

let abMemo: { minDist: number; spread: number; a: number; b: number } | null = null;

/** findAB with a one-entry memo: slider-driven re-layouts reuse the last fit. */
function findABMemo(minDist: number, spread: number): { a: number; b: number } {
  if (!abMemo || abMemo.minDist !== minDist || abMemo.spread !== spread) {
    abMemo = { minDist, spread, ...findAB(minDist, spread) };
  }
  return { a: abMemo.a, b: abMemo.b };
}

function toFitOptions(arg: ProgressCallback | FitOptions | undefined): FitOptions {
  return typeof arg === 'function' ? { onProgress: arg } : (arg ?? {});
}

function checkRefitOptions({ neighbors, refineRounds, init }: RefitOptions): void {
  if (neighbors !== undefined && !['search', 'refine', 'reuse'].includes(neighbors)) {
    throw new Error(
      `UMAP: neighbors must be 'search', 'refine' or 'reuse', got ${String(neighbors)}`
    );
  }
  if (refineRounds !== undefined && (!Number.isInteger(refineRounds) || refineRounds < 1)) {
    throw new Error(`UMAP: refineRounds must be a positive integer, got ${refineRounds}`);
  }
  if (init !== undefined && init !== 'previous') {
    throw new Error(
      `UMAP: init must be 'previous' or omitted in the options of a call, got ${String(init)}`
    );
  }
}

/**
 * Columns kept by a refinement: a third more than the graph uses, or
 * `maxNeighbors`. The next refinement starts from them, and a point that
 * enters the first `nNeighbors` was usually just behind them.
 */
function refineWidth(p: Params, n: number): number {
  return Math.min(n - 1, Math.max(p.maxNeighbors, Math.ceil((p.nNeighbors * 4) / 3)));
}

/**
 * Per-axis rescale into [0, 10], as umap-learn's `simplicial_set_embedding`
 * does to every initialisation (an axis with zero span is left at 0).
 */
function rescaleToBox(emb: Float32Array, n: number, dim: number): Float32Array {
  for (let d = 0; d < dim; d++) {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < n; i++) {
      lo = Math.min(lo, emb[i * dim + d]);
      hi = Math.max(hi, emb[i * dim + d]);
    }
    const span = hi - lo === 0 ? 1 : hi - lo;
    for (let i = 0; i < n; i++) emb[i * dim + d] = (10 * (emb[i * dim + d] - lo)) / span;
  }
  return emb;
}

/**
 * Stateful UMAP model: fit / transform / fit_transform, plus a step API for
 * real-time use.
 *
 * The model caches its three stages — k-NN search, fuzzy graph, layout — and
 * `setParams()` invalidates only the stages that depend on what changed, so a
 * parameter tweak re-runs the layout without searching neighbors again.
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
 *
 * // Real time: advance a few epochs per animation frame.
 * await umap.initializeFit(vectors);
 * while (!umap.isFinished) {
 *   await umap.step(5);
 *   draw(await umap.getEmbedding());
 * }
 * umap.setParams({ minDist: 0.5 }); // the next step() re-lays out from here
 * ```
 *
 * Calls that touch the model (`fit`, `fit_transform`, `initializeFit`,
 * `step`, `getEmbedding`, `transform`) run one at a time, in call order.
 */
export class UMAP {
  /**
   * The training embedding, row-major `[n × nComponents]`: the result of the
   * last completed fit or layout run, or the latest positions read by
   * `getEmbedding()` / set by `initializeFit()` while a run is in progress.
   * The model never mutates an array after exposing it here.
   */
  embedding: Float32Array | null = null;

  private _options: UMAPOptions;
  private _params: Params;
  private _rng: () => number;
  private _knnStage: KnnStage | null = null;
  private _graphStage: GraphStage | null = null;
  private _layoutStage: LayoutStage | null = null;
  /** setParams() set `init`: the next layout uses it instead of warm-starting. */
  private _reinit = false;
  private _queue: Promise<unknown> = Promise.resolve();
  /** dispose() calls so far, and as of the call that is running. */
  private _disposals = 0;
  private _callDisposals = 0;

  constructor(opts: UMAPOptions = {}) {
    this._params = resolveParams(opts);
    this._options = { ...opts };
    this._rng = makeRng(opts.seed);
  }

  // ── Parameters ──────────────────────────────────────────────────────────────

  /**
   * Change options on a fitted (or initialized) model. Only the stages that
   * depend on a changed option are recomputed, lazily, by the next `step()`
   * or `initializeFit()`. `transform()` keeps using the fitted options.
   *
   * - `minDist`, `spread`, `learningRate`, `repulsionStrength`,
   *   `negativeSampleRate`, `nEpochs`, `nComponents`, `backend` → layout only
   *   (cached neighbors stay valid when switching backend);
   * - `nNeighbors` (up to the neighbor count already searched, see
   *   `maxNeighbors`), `localConnectivity`, `setOpMixRatio`, `graphBackend` →
   *   graph + layout;
   * - `nNeighbors` above it, or `maxNeighbors` above it when nNeighbors needs
   *   it, `knnAlgorithm` or `metric` → k-NN + graph + layout;
   * - `seed` restarts the random stream and invalidates approximate neighbors.
   *   `debug` takes effect immediately.
   *
   * A re-run layout starts from the current embedding (a warm start), so
   * points move from where they are instead of jumping; passing `init` here
   * makes the next layout start from that initialisation instead. Passing a
   * key with value `undefined` resets it to its default. Throws, changing
   * nothing, if the merged options are invalid. Returns `this`.
   */
  setParams(opts: UMAPOptions): this {
    const merged = { ...this._options, ...opts };
    const next = resolveParams(merged);
    if (next.init instanceof Float32Array && this._knnStage) {
      checkInitShape(next.init, this._knnStage.n, next.nComponents);
    }
    this._options = merged;
    this._params = next;
    if ('seed' in opts) this._rng = makeRng(opts.seed);
    if ('init' in opts) this._reinit = true;
    return this;
  }

  // ── Progress / status ───────────────────────────────────────────────────────

  /** Epochs completed by the current layout run (0 before any run). */
  get epoch(): number {
    return this._layoutStage?.run.epoch ?? 0;
  }

  /** Total epochs of the current layout run (0 before any run). */
  get totalEpochs(): number {
    return this._layoutStage?.run.nEpochs ?? 0;
  }

  /**
   * How the cached training neighbors were obtained: the search used, or
   * `'refined'` / `'reused'` after a call that started from the previous lists
   * (see {@link RefitOptions}). Null before fitting or after dispose().
   */
  get activeKnnAlgorithm(): ActiveKnnAlgorithm | null {
    return this._knnStage?.knn.algorithm ?? null;
  }

  /** Backend of the current layout run, or `null` before any run. */
  get activeBackend(): 'gpu' | 'cpu' | null {
    return this._layoutStage?.run.backend ?? null;
  }

  /**
   * True when the current layout run has completed all its epochs and no
   * `setParams()` change is waiting to be applied, i.e. `step()` has nothing
   * left to do.
   */
  get isFinished(): boolean {
    const p = this._params;
    const knn = this._knnStage;
    const layout = this._layoutStage;
    if (!knn || !layout || layout.run.live) return false;
    return this._knnValid(p) && this._graphValid(p, knn) && this._layoutValid(p, layout.graph);
  }

  // ── Fitting ─────────────────────────────────────────────────────────────────

  /**
   * Train UMAP on `vectors`: k-NN search, fuzzy graph, initialisation and all
   * SGD epochs. Stores the result in `this.embedding` and keeps a copy of the
   * training data so that transform() can project new points later.
   * Returns `this` for chaining.
   *
   * Recomputes every stage from `vectors`, unless {@link RefitOptions} allow
   * starting from the previous neighbors or embedding. To re-lay out the same
   * data with other parameters, use `setParams()` and `step()` (or
   * `initializeFit()` without arguments).
   *
   * The second argument is a progress callback or {@link FitOptions}:
   * returning `false` from the callback stops early and keeps the partial
   * embedding; aborting the signal rejects and leaves the previous model
   * untouched. If the fit fails or is aborted, the previous model stays
   * usable.
   */
  async fit(vectors: UMAPInput, onProgress?: ProgressCallback | FitOptions): Promise<this> {
    const options = toFitOptions(onProgress);
    const { onProgress: callback, signal } = options;
    checkRefitOptions(options);
    await this._exclusive(async () => {
      signal?.throwIfAborted();
      this._throwIfDisposed();
      const p = this._params;
      const knn = await this._newKnnStage(vectors, 'UMAP.fit()', p, options, signal);
      let graph: GraphStage | null = null;
      let layout: LayoutStage | null = null;
      try {
        signal?.throwIfAborted();
        const warm = options.init ? await this._previousEmbedding(p, knn.n) : null;
        graph = await this._buildGraph(knn, p, startsSpectral(p, warm), signal);
        layout = await this._startLayout(graph, p, warm, signal);
        if (p.debug) console.time('sgd');
        await this._runToEnd(layout.run, callback, signal);
        if (p.debug) console.timeEnd('sgd');
        const result = await layout.run.read();
        signal?.throwIfAborted();
        layout.run.end();
        this._commit(knn, graph, layout, result, p);
      } catch (err) {
        layout?.run.end();
        releaseStages(knn, graph);
        throw err;
      }
    });
    return this;
  }

  /**
   * Prepare a layout run without running any epoch, for driving the
   * optimization with `step()`. Returns the run's total number of epochs.
   *
   * With `vectors`: computes the k-NN, graph and initial embedding of the new
   * data (like the first half of `fit()`); `this.embedding` becomes the
   * initial positions. If it fails, the previous model stays usable.
   * {@link RefitOptions} let data that changed a little start from the
   * previous neighbors and embedding.
   *
   * Without arguments: starts a new run on the data already loaded, reusing
   * the k-NN and graph when still valid for the current options, and starting
   * from the current embedding (unless `init` was passed to `setParams()` and
   * the options do not ask for `'previous'`). The neighbor options only apply
   * to new data.
   */
  async initializeFit(vectors?: UMAPInput, options: RefitOptions = {}): Promise<number> {
    checkRefitOptions(options);
    return this._exclusive(async () => {
      const p = this._params;
      if (vectors === undefined) {
        if (!this._knnStage) {
          throw new Error('UMAP.initializeFit(): pass the data, or call fit() first');
        }
        return (await this._refresh(true, options.init === 'previous')).run.nEpochs;
      }
      this._throwIfDisposed();
      const knn = await this._newKnnStage(vectors, 'UMAP.initializeFit()', p, options);
      let graph: GraphStage | null = null;
      let layout: LayoutStage | null = null;
      try {
        const warm = options.init ? await this._previousEmbedding(p, knn.n) : null;
        graph = await this._buildGraph(knn, p, startsSpectral(p, warm));
        layout = await this._startLayout(graph, p, warm);
        this._commit(knn, graph, layout, layout.initial, p);
      } catch (err) {
        layout?.run.end();
        releaseStages(knn, graph);
        throw err;
      }
      return layout.run.nEpochs;
    });
  }

  /**
   * Advance the current layout run by up to `nEpochs` epochs (default 1) and
   * return the number of epochs completed so far in that run.
   *
   * If `setParams()` changed something since the last call, first rebuilds
   * whatever it invalidated and starts a new run (warm-started from the
   * current embedding); `totalEpochs` then refers to the new run. A no-op once
   * the run has finished (see `isFinished`).
   *
   * On the GPU, the call submits epochs and periodically waits to bound the
   * queue. It skips intermediate readbacks, so use `getEmbedding()` when you need them. When the
   * run completes, the final embedding is read back, stored in
   * `this.embedding`, and the run's GPU buffers are released.
   */
  async step(nEpochs = 1): Promise<number> {
    if (!Number.isInteger(nEpochs) || nEpochs < 0) {
      throw new Error(`UMAP.step(): nEpochs must be a non-negative integer, got ${nEpochs}`);
    }
    return this._exclusive(async () => {
      if (!this._knnStage) {
        throw new Error('UMAP.step(): call initializeFit() or fit() first');
      }
      const layout = await this._refresh(false);
      const { run } = layout;
      if (!run.live) return run.epoch;
      try {
        await run.runEpochs(nEpochs);
        if (!run.live) {
          const result = await run.read();
          run.end();
          if (this._layoutStage === layout) this.embedding = result;
        }
      } catch (err) {
        run.end();
        layout.failed = true;
        throw err;
      }
      return run.epoch;
    });
  }

  /**
   * The current training embedding, row-major `[n × nComponents]`, also
   * stored in `this.embedding`.
   *
   * While a GPU run is in progress this is a GPU→CPU readback (a buffer copy
   * plus `mapAsync`, typically well under a millisecond of GPU time but a full
   * round trip of latency): call it when you draw, not after every epoch. On
   * the CPU it is a copy of the positions. Once a run has finished it returns
   * the stored result without any copy.
   */
  async getEmbedding(): Promise<Float32Array> {
    return this._exclusive(async () => {
      const run = this._layoutStage?.run;
      if (run?.live) this.embedding = await run.read();
      if (!this.embedding) {
        throw new Error('UMAP.getEmbedding(): call initializeFit() or fit() first');
      }
      return this.embedding;
    });
  }

  /**
   * Project new (unseen) `vectors` into the embedding space learned by fit().
   * Must be called after fit() (or initializeFit()).
   *
   * The training embedding is kept fixed; only the new-point positions are
   * optimised. Returns a Float32Array of shape [vectors.length × nComponents].
   * Uses the options the current training embedding was laid out with.
   *
   * The new points' neighbors are found by exact search among the training
   * points, with the metric of the training neighbors, on the backend of
   * those options (`'auto'`: the GPU for large batches, see
   * {@link UMAPBackend}); the optimization runs on the CPU, yielding to the
   * event loop between epochs.
   *
   * `vectors` is copied before this returns. The projection itself waits for
   * the model calls made before it, and uses the model they leave.
   *
   * @param normalize - When `true`, min-max normalise each dimension of the
   *   returned embedding to [0, 1].  The stored training embedding is never
   *   mutated.  Defaults to `false`.
   */
  async transform(vectors: UMAPInput, normalize = false): Promise<Float32Array> {
    const input = normalizeInput(vectors, 'UMAP.transform()');
    const queries = input.flat?.slice() ?? flattenRows(input.rows, input.dim);
    // Queued: the optimization yields, and draws from the model's random stream.
    return this._exclusive(() => this._transform(queries, input.n, input.dim, normalize));
  }

  private async _transform(
    queries: Float32Array,
    nNew: number,
    dim: number,
    normalize: boolean
  ): Promise<Float32Array> {
    if (!this.embedding) {
      throw new Error('UMAP.transform() must be called after fit()');
    }
    const knnStage = this._knnStage;
    const layout = this._layoutStage;
    if (!knnStage || !layout) {
      throw new Error('UMAP.transform(): the model was disposed; call fit() again first');
    }

    if (dim !== knnStage.dim) {
      throw new Error(
        `UMAP.transform(): points have ${dim} dimensions but the model was fitted on ${knnStage.dim}`
      );
    }
    const p = layout.params;
    const k = layout.graph.k;
    const nc = p.nComponents;
    const nTrain = knnStage.n;
    const train = this.embedding;
    // umap-learn: 100 epochs (30 above 10,000 new points), or nEpochs / 3.
    const nEpochs =
      p.nEpochs === undefined ? (nNew <= 10_000 ? 100 : 30) : Math.floor(p.nEpochs / 3);

    // 1. Find neighbors of new points inside the training set
    if (p.debug) console.time('knn');
    const knn = await computeKnn({
      train: knnStage.data,
      n: nTrain,
      dim,
      k,
      queries,
      backend: p.backend,
      metric: knnStage.metric,
    });
    if (p.debug) {
      console.timeEnd('knn');
      console.log(`UMAP: transform k-NN ran on the ${knn.backend.toUpperCase()}`);
    }

    // 2. Build bipartite fuzzy-weight graph (new → training, no symmetrization)
    const graph = computeFuzzyGraphFromKnn(knn, k, {
      bipartite: true,
      localConnectivity: p.localConnectivity,
      disconnectionDistance: disconnectionDistance(knnStage),
    });

    // 3. Initialize (umap-learn's init_graph_transform): a point with a
    //    weight-1 neighbor starts on it (the lowest such training index);
    //    otherwise at the weighted average of its training neighbors.
    const embeddingNew = new Float32Array(nNew * nc);
    // The bipartite graph is in query order, so one scratch row suffices.
    const sums = new Float64Array(nc);
    let centre: Float64Array | undefined;
    let e = 0;
    for (let i = 0; i < nNew; i++) {
      sums.fill(0);
      let weight = 0;
      let exact = -1;
      while (e < graph.rows.length && graph.rows[e] === i) {
        const j = graph.cols[e];
        const w = graph.vals[e++];
        if (w === 1 && (exact < 0 || j < exact)) exact = j;
        weight += w;
        for (let d = 0; d < nc; d++) sums[d] += w * train[j * nc + d];
      }
      if (weight === 0) {
        // umap-learn returns NaN here. Keep disconnected queries finite.
        if (!centre) {
          centre = new Float64Array(nc);
          for (let t = 0; t < nTrain; t++) {
            for (let d = 0; d < nc; d++) centre[d] += train[t * nc + d];
          }
          for (let d = 0; d < nc; d++) centre[d] /= nTrain;
        }
        embeddingNew.set(centre, i * nc);
      } else {
        for (let d = 0; d < nc; d++) {
          embeddingNew[i * nc + d] = exact >= 0 ? train[exact * nc + d] : sums[d] / weight;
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
    const run = new CpuSgdRun(
      embeddingNew,
      train,
      pruned.rows,
      pruned.cols,
      epochsPerSample,
      nTrain,
      nc,
      nEpochs,
      {
        a: layout.a,
        b: layout.b,
        gamma: p.repulsionStrength,
        negativeSampleRate: p.negativeSampleRate,
        learningRate: p.learningRate / 4,
      },
      false,
      this._rng
    );
    let lastYield = performance.now();
    while (run.epoch < nEpochs) {
      run.runEpochs(1);
      lastYield = await yieldIfDue(lastYield);
    }
    return normalize ? normalizeEmbedding(embeddingNew, nNew, nc) : embeddingNew;
  }

  /**
   * Convenience method equivalent to `fit(vectors)` followed by
   * `transform(vectors)` — but more efficient because the training embedding
   * is returned directly without a second optimization pass.
   *
   * @param onProgress - A progress callback or {@link FitOptions}, as in fit().
   * @param normalize - When `true`, min-max normalise each dimension of the
   *   returned embedding to [0, 1].  `this.embedding` is never mutated.
   *   Defaults to `false`.
   */
  async fit_transform(
    vectors: UMAPInput,
    onProgress?: ProgressCallback | FitOptions,
    normalize = false
  ): Promise<Float32Array> {
    await this.fit(vectors, onProgress);
    const embedding = this.embedding!;
    const nc = this._layoutStage!.params.nComponents;
    return normalize ? normalizeEmbedding(embedding, embedding.length / nc, nc) : embedding;
  }

  /**
   * Release any GPU buffers of a layout run in progress and drop the cached
   * training data, k-NN lists and graph. GPU buffers kept between calls (only
   * with `graphBackend: 'gpu'`) are released once the calls made before this
   * one have settled. `embedding` is kept; transform() and step() throw
   * until fit() or initializeFit(vectors) is called again. A fit() or
   * initializeFit() in progress when dispose() is called rejects, and so does a
   * step() that is starting a new run or waiting on the GPU.
   */
  dispose(): void {
    const { _knnStage: knn, _graphStage: graph } = this;
    this._disposals++;
    this._layoutStage?.run.end();
    this._layoutStage = null;
    this._graphStage = null;
    this._knnStage = null;
    // A call in progress may still read them.
    void this._queue.then(() => releaseStages(knn, graph));
  }

  // ── Stages ──────────────────────────────────────────────────────────────────

  /** Run `fn` after every previously queued model operation has settled. */
  private _exclusive<T>(fn: () => Promise<T>): Promise<T> {
    const disposals = this._disposals;
    const result = this._queue.then(() => {
      this._callDisposals = disposals;
      return fn();
    });
    this._queue = result.then(
      () => undefined,
      () => undefined
    );
    return result;
  }

  /** Reject the running call if dispose() was called after it. */
  private _throwIfDisposed(): void {
    if (this._callDisposals !== this._disposals) {
      throw new Error('UMAP: the model was disposed during this call');
    }
  }

  private _knnValid(p: Params): boolean {
    const s = this._knnStage;
    return (
      !!s &&
      s.metric === p.metric &&
      s.algorithm === p.knnAlgorithm &&
      (Object.is(s.seed, p.seed) || s.knn.algorithm === 'exact') &&
      Math.min(p.nNeighbors, s.n - 1) <= s.k
    );
  }

  private _graphValid(p: Params, knn: KnnStage): boolean {
    const g = this._graphStage;
    return (
      !!g &&
      g.knn === knn &&
      g.k === Math.min(p.nNeighbors, knn.n - 1) &&
      g.localConnectivity === p.localConnectivity &&
      g.setOpMixRatio === p.setOpMixRatio &&
      g.gpuWanted === wantsGpuGraph(p, knn.n)
    );
  }

  private _layoutValid(p: Params, graph: GraphStage): boolean {
    const l = this._layoutStage;
    return !!l && !l.failed && !this._reinit && l.graph === graph && l.key === layoutKey(p);
  }

  /**
   * The current positions, if they are an embedding of `n` points in the
   * current number of components.
   */
  private async _previousEmbedding(p: Params, n: number): Promise<Float32Array | null> {
    const layout = this._layoutStage;
    if (!layout || layout.graph.knn.n !== n || layout.params.nComponents !== p.nComponents) {
      return null;
    }
    const current = layout.run.live ? await layout.run.read() : this.embedding;
    return current?.length === n * p.nComponents ? current : null;
  }

  /** Validate `vectors` and find their neighbors, as `refit` asks. */
  private async _newKnnStage(
    vectors: UMAPInput,
    what: string,
    p: Params,
    refit: RefitOptions,
    signal?: AbortSignal
  ): Promise<KnnStage> {
    const input = normalizeInput(vectors, what);
    const { n, dim } = input;
    if (n < 2) {
      throw new Error(`${what}: at least 2 points are required`);
    }
    const data = input.flat?.slice() ?? flattenRows(input.rows, dim);
    const { neighbors = 'search', refineRounds = 1 } = refit;
    const old = this._knnStage;
    const usable =
      !!old &&
      old.n === n &&
      old.dim === dim &&
      old.metric === p.metric &&
      old.k >= Math.min(p.maxNeighbors, n - 1);
    if (neighbors === 'search' || !usable) return this._buildKnn(data, n, dim, p, signal);
    const rounds = neighbors === 'refine' ? refineRounds : 0;
    return this._buildKnn(data, n, dim, p, signal, { old, rounds });
  }

  /**
   * k-NN at max(nNeighbors, maxNeighbors), clamped to n - 1 as umap-learn
   * truncates n_neighbors; the count includes the point itself. With `from`,
   * the lists of an earlier stage on the same points replace the search.
   */
  private async _buildKnn(
    data: Float32Array,
    n: number,
    dim: number,
    p: Params,
    signal?: AbortSignal,
    from?: { old: KnnStage; rounds: number }
  ): Promise<KnnStage> {
    const previous = from?.old.knn;
    if (previous instanceof ResidentKnn && !previous.usable) {
      // Lost with the device: there is nothing to start from.
      return this._buildKnn(data, n, dim, p, signal);
    }
    const k = Math.min(p.maxNeighbors, n - 1);
    let columns = k;
    if (from) {
      columns = refineWidth(p, n);
      // Reusing keeps the columns a refinement added, for the next one.
      if (from.rounds === 0) columns = Math.min(columns, from.old.knn.k);
    }
    if (p.debug) console.time('knn');
    const { metric, knnAlgorithm: algorithm, seed } = p;
    const refits = from ? from.old.refits + 1 : 0;
    const search = {
      train: data,
      n,
      dim,
      k: columns,
      metric,
      // Each refit draws other random candidates.
      seed: seed === undefined ? undefined : seed + refits,
      signal,
    };
    let knn: KnnLists | ResidentKnn | null = null;
    let { backend } = p;
    if (from && wantsGpuGraph(p, n)) {
      try {
        knn = await refineOnGpu(search, { lists: from.old.knn, rounds: from.rounds });
      } catch (err) {
        fallBackToCpu(err, backend, 'k-NN', signal);
        backend = 'cpu';
      }
    }
    if (!knn) {
      let start: KnnSearch['start'];
      if (from) {
        const old = from.old.knn;
        try {
          const lists = old instanceof ResidentKnn ? await old.read() : old;
          start = { lists, rounds: from.rounds };
        } catch {
          // Lost with the device: search the new data instead.
          if (p.debug) console.timeEnd('knn');
          return this._buildKnn(data, n, dim, p, signal);
        }
      }
      knn = await computeKnn({ ...search, backend, algorithm, start });
    }
    if (p.debug) {
      console.timeEnd('knn');
      console.log(
        `UMAP: k-NN (${metric}, ${knn.algorithm}) ran on the ${knn.backend.toUpperCase()}`
      );
    }
    return { data, metric, algorithm, seed, n, dim, k, knn, refits };
  }

  /**
   * Fuzzy graph from the first `k` columns of the sorted neighbor lists. The
   * bandwidths come from the cached graph when only setOpMixRatio changed.
   */
  private async _buildGraph(
    knn: KnnStage,
    p: Params,
    onCpu: boolean,
    signal?: AbortSignal
  ): Promise<GraphStage> {
    const { localConnectivity, setOpMixRatio } = p;
    const stage: GraphStage = {
      knn,
      k: Math.min(p.nNeighbors, knn.n - 1),
      localConnectivity,
      setOpMixRatio,
      gpuWanted: wantsGpuGraph(p, knn.n),
      smoothed: null,
      graph: null,
      gpu: null,
    };
    if (p.debug) console.time('fuzzy-set');
    if (stage.gpuWanted && !onCpu) {
      try {
        const device = await getGPUDevice();
        if (!device) throw new Error('WebGPU is not available');
        const { knn: kept } = knn;
        const lists =
          kept instanceof ResidentKnn && kept.usableOn(device)
            ? kept
            : await this._cpuLists(knn, p, signal);
        stage.gpu = await buildGpuGraph(
          device,
          lists,
          { ...stage, disconnectionDistance: disconnectionDistance(knn) },
          signal
        );
      } catch (err) {
        fallBackToCpu(err, p.backend, 'fuzzy graph', signal);
      }
    }
    if (!stage.gpu) await this._cpuGraph(stage, p, signal);
    if (p.debug) console.timeEnd('fuzzy-set');
    return stage;
  }

  /** The graph of `stage` on the CPU, computed the first time it is needed. */
  private async _cpuGraph(stage: GraphStage, p: Params, signal?: AbortSignal): Promise<FuzzyGraph> {
    if (stage.graph) return stage.graph;
    const { knn, k, localConnectivity, setOpMixRatio } = stage;
    const lists = await this._cpuLists(knn, p, signal);
    const cutoff = disconnectionDistance(knn);
    const old = this._graphStage;
    stage.smoothed =
      old?.smoothed && old.knn === knn && old.k === k && old.localConnectivity === localConnectivity
        ? old.smoothed
        : smoothTrainingKnn(lists, k, localConnectivity, cutoff);
    stage.graph = computeFuzzyGraphFromKnn(lists, k, {
      setOpMixRatio,
      localConnectivity,
      disconnectionDistance: cutoff,
      smoothed: stage.smoothed,
    });
    return stage.graph;
  }

  /**
   * The neighbor lists of `stage` on the CPU: a readback, once, if they are on
   * the GPU. If they were lost there, searches the stage's data again.
   */
  private async _cpuLists(stage: KnnStage, p: Params, signal?: AbortSignal): Promise<KnnLists> {
    const { knn, data, n, dim, k, metric, algorithm, seed } = stage;
    if (!(knn instanceof ResidentKnn)) return knn;
    try {
      return await knn.read();
    } catch (err) {
      console.warn('The neighbor lists on the GPU were lost, searching again:', err);
      const { backend } = p;
      const lists = await computeKnn({
        train: data,
        n,
        dim,
        k,
        backend,
        metric,
        algorithm,
        seed,
        signal,
      });
      knn.destroy();
      stage.knn = lists;
      return lists;
    }
  }

  /**
   * Prune the graph for this run's epoch count, compute the initial
   * embedding (or take `warm`) and start the optimizer, following umap-learn's
   * `simplicial_set_embedding`.
   */
  private async _startLayout(
    graph: GraphStage,
    p: Params,
    warm: Float32Array | null,
    signal?: AbortSignal
  ): Promise<LayoutStage> {
    // setParams({ seed }) may replace the generator while spectralInit yields.
    const rng = this._rng;
    const n = graph.knn.n;
    const nc = p.nComponents;
    const nEpochs = p.nEpochs ?? (n > 10_000 ? 200 : 500);

    // Drop edges too weak to be sampled even once.
    const defaultEpochs = n <= 10_000 ? 500 : 200;
    const pruneEpochs = nEpochs > 10 ? nEpochs : defaultEpochs;
    const cpuEdges = async (): Promise<EdgeSchedule> => {
      const pruned = pruneGraph(await this._cpuGraph(graph, p, signal), pruneEpochs);
      return { graph: pruned, epochsPerSample: computeEpochsPerSample(pruned.vals, nEpochs) };
    };
    const gpuGraph = startsSpectral(p, warm) ? null : graph.gpu;
    const edges = gpuGraph ? null : await cpuEdges();
    const empty = edges ? edges.graph.rows.length === 0 : gpuGraph!.maxWeight === 0;

    let initial: Float32Array;
    if (warm) {
      initial = warm.slice();
    } else if (p.init instanceof Float32Array) {
      checkInitShape(p.init, n, nc);
      initial = rescaleToBox(Float32Array.from(p.init), n, nc);
    } else if (p.init === 'random') {
      // umap-learn: uniform(-10, 10) in float32, then the [0, 10] rescale.
      initial = new Float32Array(n * nc);
      for (let i = 0; i < initial.length; i++) initial[i] = -10 + 20 * rng();
      rescaleToBox(initial, n, nc);
    } else {
      // Spectral initial embedding, scaled into [0, 10].
      if (p.debug) console.time('init');
      initial = await spectralInit(edges!.graph, n, nc, rng, graph.knn, graph.knn.metric, signal);
      if (p.debug) console.timeEnd('init');
    }

    const { a, b } = findABMemo(p.minDist, p.spread);
    const run = await LayoutRun.start({
      // An empty graph has nothing to run on the GPU.
      ...(gpuGraph && !empty ? { gpuGraph, pruneEpochs, cpuEdges } : (edges ?? (await cpuEdges()))),
      initial,
      nVertices: n,
      nComponents: nc,
      // Nothing to optimize without epochs or edges.
      nEpochs: empty ? 0 : nEpochs,
      params: {
        a,
        b,
        gamma: p.repulsionStrength,
        negativeSampleRate: p.negativeSampleRate,
        learningRate: p.learningRate,
      },
      rng,
      backend: p.backend,
    });
    return { graph, key: layoutKey(p), params: p, a, b, initial, run, failed: false };
  }

  /**
   * Bring the cached stages up to date with the current options and return
   * the layout stage. Rebuilds the k-NN and the graph only when they are
   * stale; starts a new layout run when the layout is stale or `restart` is
   * set, warm-started from the current positions unless `init` was set by
   * setParams() (and `warmStart` does not override it) or the shape changed.
   */
  private async _refresh(restart: boolean, warmStart = false): Promise<LayoutStage> {
    const p = this._params;
    const old = this._knnStage!;
    const knn = this._knnValid(p) ? old : await this._buildKnn(old.data, old.n, old.dim, p);
    const cached = this._graphValid(p, knn) ? this._graphStage : null;
    const layout = this._layoutStage;
    if (cached && layout && !restart && this._layoutValid(p, cached)) return layout;

    let warm: Float32Array | null = null;
    if (warmStart || !this._reinit) {
      warm = layout && layout.run.live ? await layout.run.read() : this.embedding;
      if (warm && warm.length !== knn.n * p.nComponents) warm = null;
    }
    let graph: GraphStage | null = null;
    let next: LayoutStage | null = null;
    try {
      // A graph lost with its device is built again.
      graph =
        cached && (cached.graph || cached.gpu?.usable)
          ? cached
          : await this._buildGraph(knn, p, startsSpectral(p, warm));
      next = await this._startLayout(graph, p, warm);
      this._commit(knn, graph, next, next.initial, p);
      return next;
    } catch (err) {
      next?.run.end();
      releaseStages(knn === old ? null : knn, graph === cached ? null : graph);
      throw err;
    }
  }

  /**
   * Install new stages, releasing the ones they replace. Throws, installing
   * nothing, if the model was disposed since the call.
   */
  private _commit(
    knn: KnnStage,
    graph: GraphStage,
    layout: LayoutStage,
    embedding: Float32Array,
    p: Params
  ): void {
    this._throwIfDisposed();
    if (this._layoutStage && this._layoutStage !== layout) this._layoutStage.run.end();
    if (!layout.run.live) layout.run.end();
    releaseStages(
      this._knnStage === knn ? null : this._knnStage,
      this._graphStage === graph ? null : this._graphStage
    );
    this._knnStage = knn;
    this._graphStage = graph;
    this._layoutStage = layout;
    this.embedding = embedding;
    // A setParams({ init }) made while this was computing still applies.
    if (this._params === p) this._reinit = false;
  }

  /**
   * fit()'s optimization loop: the same epochs step() runs, in chunks of one
   * epoch on the CPU and GPU_FIT_CHUNK on the GPU, with a progress call and
   * an abort check after each chunk.
   */
  private async _runToEnd(
    run: LayoutRun,
    onProgress: ProgressCallback | undefined,
    signal: AbortSignal | undefined
  ): Promise<void> {
    let lastYield = performance.now();
    while (run.live) {
      signal?.throwIfAborted();
      await run.runEpochs(run.backend === 'gpu' ? GPU_FIT_CHUNK : 1);
      if (onProgress && onProgress(run.epoch - 1, run.nEpochs) === false) return;
      this._throwIfDisposed();
      if (run.backend === 'cpu') lastYield = await yieldIfDue(lastYield);
    }
    signal?.throwIfAborted();
  }
}

/** Distance from which two points are not linked. Set by the metric. */
function disconnectionDistance(knn: KnnStage): number {
  return isAngular(knn.metric) ? 2 : Infinity;
}

/** Destroy the GPU buffers that stages keep between calls. */
function releaseStages(knn: KnnStage | null, graph: GraphStage | null): void {
  if (knn?.knn instanceof ResidentKnn) knn.knn.destroy();
  graph?.gpu?.destroy();
}

function checkInitShape(init: Float32Array, n: number, nComponents: number): void {
  if (init.length !== n * nComponents) {
    throw new Error(
      `UMAP: init has ${init.length} values, expected n * nComponents = ` +
        `${n} * ${nComponents} = ${n * nComponents}`
    );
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
      result[i * nComponents + d] = range > 0 ? (embedding[i * nComponents + d] - min) / range : 0;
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
  if (m === graph.vals.length) return graph;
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
export function computeEpochsPerSample(weights: Float32Array, nEpochs: number): Float64Array {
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
