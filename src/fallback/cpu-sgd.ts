import type { FuzzyGraph } from '../fuzzy-set.js';

export interface CPUSgdParams {
  a: number;
  b: number;
  /** Repulsion weight (umap-learn `repulsion_strength`). Default 1. */
  gamma?: number;
  /** Negative samples per positive sample (umap-learn `negative_sample_rate`). Default 5. */
  negativeSampleRate?: number;
  /** Initial learning rate (umap-learn `learning_rate`). Default 1. */
  learningRate?: number;
}

/** Per-epoch learning rates of umap-learn's "compatibility" optimizer. */
export function alphaSchedule(learningRate: number, nEpochs: number): Float64Array {
  // `_create_alpha_schedule("compatibility")`: the first two epochs both use
  // the initial rate, then it decays linearly: lr * (1 - (n - 1) / nEpochs).
  const schedule = new Float64Array(nEpochs);
  let alpha = learningRate;
  for (let n = 0; n < nEpochs; n++) {
    schedule[n] = alpha;
    alpha = learningRate * (1 - n / nEpochs);
  }
  return schedule;
}

function clip(v: number): number {
  return v > 4 ? 4 : v < -4 ? -4 : v;
}

const floatView = new Float32Array(1);
const bitsView = new Uint32Array(floatView.buffer);

/** Largest exponent the tables cover: `findAB` gives 0.3 to 1.93. */
const MAX_TABLE_B = 3;

/** The gradient's constants, and tables for `x ** b` with x a float32. @internal */
export interface Curve {
  a: number;
  b: number;
  /** `-2ab`, the numerator of the attractive gradient. */
  attract: number;
  /** `2 * gamma * b`, the numerator of the repulsive gradient. */
  repel: number;
  /** Exponent fields 1 to `normals` use the tables: 254, or 0 for none. */
  normals: number;
  /** `(2 ** (field - 127)) ** b` for each exponent field. */
  exponents: Float64Array;
  /** `m ** b` at the midpoint m of each of 2048 mantissa intervals. */
  mantissas: Float64Array;
  /** `2 ** -23 / m`: turns a mantissa offset into a relative one. */
  steps: Float64Array;
  /** Second and third binomial coefficients of `(1 + r) ** b`. */
  c2: number;
  c3: number;
}

/** @internal Exposed for tests. */
export function makeCurve(a: number, b: number, gamma: number): Curve {
  const exponents = new Float64Array(256);
  for (let e = 1; e < 255; e++) exponents[e] = Math.pow(2 ** (e - 127), b);
  const mantissas = new Float64Array(2048);
  const steps = new Float64Array(2048);
  for (let i = 0; i < 2048; i++) {
    const m = 1 + (i + 0.5) / 2048;
    mantissas[i] = Math.pow(m, b);
    steps[i] = 1 / (m * 8388608);
  }
  const c2 = (b * (b - 1)) / 2;
  return {
    a,
    b,
    attract: -2 * a * b,
    repel: 2 * gamma * b,
    normals: b > 0 && b <= MAX_TABLE_B ? 254 : 0,
    exponents,
    mantissas,
    steps,
    c2,
    c3: (c2 * (b - 2)) / 3,
  };
}

/**
 * `x ** curve.b` for a non-negative float32 x, or -1 when the tables don't
 * cover x (zero, denormal, infinite, NaN). With x = 2^e * m * (1 + r), m the
 * midpoint of x's mantissa interval and |r| < 2^-12, the powers of 2^e and m
 * are looked up and `(1 + r) ** b` is a cubic: within 1e-15 of `Math.pow`,
 * relative.
 *
 * @internal Exposed for tests.
 */
export function tablePow(x: number, curve: Curve): number {
  floatView[0] = x;
  const bits = bitsView[0];
  const field = bits >>> 23;
  if (field === 0 || field > curve.normals) return -1;
  const i = (bits >>> 12) & 2047;
  const r = ((bits & 4095) - 2048) * curve.steps[i];
  return (
    curve.exponents[field] *
    curve.mantissas[i] *
    (1 + r * (curve.b + r * (curve.c2 + r * curve.c3)))
  );
}

/** Attractive gradient over the coordinate difference, at squared distance > 0. */
function attraction(distSq: number, curve: Curve): number {
  const p = tablePow(distSq, curve);
  if (p < 0) {
    const { a, b } = curve;
    return (curve.attract * Math.pow(distSq, b - 1)) / (a * Math.pow(distSq, b) + 1);
  }
  // x ** (b - 1) = x ** b / x.
  return (curve.attract * p) / (distSq * (curve.a * p + 1));
}

/** Repulsive gradient over the coordinate difference, at squared distance > 0. */
function repulsion(distSq: number, curve: Curve): number {
  let p = tablePow(distSq, curve);
  if (p < 0) p = Math.pow(distSq, curve.b);
  return curve.repel / ((0.001 + distSq) * (curve.a * p + 1));
}

/**
 * umap-learn's `optimize_layout_euclidean` with the default "compatibility"
 * optimizer (`_optimize_layout_euclidean_single_epoch`), run sequentially:
 * every update is applied immediately, in edge order.
 *
 * Per epoch n, each edge with `epoch_of_next_sample <= n` gets one attractive
 * step (moving the tail too when `moveOther`), then
 * `int((n - epoch_of_next_negative_sample) / epochs_per_negative_sample)`
 * repulsive steps against uniformly drawn tail vertices, where
 * `epochs_per_negative_sample = epochs_per_sample / negativeSampleRate`.
 * Gradients are clipped to ±4; a zero distance gives no update.
 *
 * Resumable: the sampling schedule lives in the object, so running the epochs
 * in several `runEpochs()` calls gives exactly the same result as one call.
 * Mutates `headEmbedding` (and `tailEmbedding` when `moveOther`) in place.
 *
 * @internal
 */
export class CpuSgdRun {
  /** Number of epochs completed so far. */
  epoch = 0;
  private readonly epochOfNextSample: Float64Array;
  private readonly epochsPerNegativeSample: Float64Array;
  private readonly epochOfNextNegativeSample: Float64Array;
  private readonly alphas: Float64Array;
  private readonly negativeSampleRate: number;
  private readonly curve: Curve;

  constructor(
    readonly headEmbedding: Float32Array,
    private readonly tailEmbedding: Float32Array,
    private readonly head: Uint32Array,
    private readonly tail: Uint32Array,
    private readonly epochsPerSample: ArrayLike<number>,
    private readonly nTailVertices: number,
    private readonly dim: number,
    readonly nEpochs: number,
    params: CPUSgdParams,
    private readonly moveOther: boolean,
    private readonly rng: () => number
  ) {
    const { a, b, gamma = 1.0, negativeSampleRate = 5, learningRate = 1.0 } = params;
    const nEdges = head.length;
    this.negativeSampleRate = negativeSampleRate;
    this.curve = makeCurve(a, b, gamma);
    this.epochOfNextSample = new Float64Array(epochsPerSample);
    this.epochsPerNegativeSample = new Float64Array(nEdges);
    for (let e = 0; e < nEdges; e++) {
      this.epochsPerNegativeSample[e] = epochsPerSample[e] / negativeSampleRate;
    }
    this.epochOfNextNegativeSample = this.epochsPerNegativeSample.slice();
    this.alphas = alphaSchedule(learningRate, nEpochs);
  }

  /**
   * Run up to `count` more epochs (never past `nEpochs`), calling
   * `onEpoch(epoch, nEpochs)` after each one; if it returns `false`, stop after
   * that epoch. Returns the number of epochs run.
   */
  runEpochs(count: number, onEpoch?: (epoch: number, nEpochs: number) => unknown): number {
    const { nEpochs } = this;
    const end = Math.min(nEpochs, this.epoch + Math.max(0, Math.floor(count)));
    const start = this.epoch;
    for (let n = start; n < end; n++) {
      if (this.dim === 2) this.runEpoch2d(n);
      else this.runEpoch(n);
      this.epoch = n + 1;
      if (onEpoch?.(n, nEpochs) === false) break;
    }
    return this.epoch - start;
  }

  /** One epoch, for any `dim`. */
  private runEpoch(n: number): void {
    const { headEmbedding, tailEmbedding, head, tail, epochsPerSample } = this;
    const { nTailVertices, dim, moveOther, rng, curve, epochOfNextSample } = this;
    const nEdges = head.length;
    const f32 = Math.fround;
    const alpha = this.alphas[n];
    for (let e = 0; e < nEdges; e++) {
      // Edges with no weight (epochs_per_sample == -1) never fire; umap-learn
      // removes them before optimizing.
      if (!(epochsPerSample[e] > 0) || epochOfNextSample[e] > n) continue;

      const cur = head[e] * dim;
      const oth = tail[e] * dim;

      // rdist in float32, as in umap-learn.
      let distSq = 0;
      for (let d = 0; d < dim; d++) {
        const diff = f32(headEmbedding[cur + d] - tailEmbedding[oth + d]);
        distSq = f32(distSq + f32(diff * diff));
      }
      const pull = distSq > 0 ? attraction(distSq, curve) : 0;
      for (let d = 0; d < dim; d++) {
        const gradD = clip(pull * (headEmbedding[cur + d] - tailEmbedding[oth + d]));
        headEmbedding[cur + d] += gradD * alpha;
        if (moveOther) tailEmbedding[oth + d] += -gradD * alpha;
      }

      epochOfNextSample[e] += epochsPerSample[e];
      const nNeg = this.negativeSamples(e, n);
      for (let p = 0; p < nNeg; p++) {
        const neg = Math.floor(rng() * nTailVertices) * dim;
        let negDistSq = 0;
        for (let d = 0; d < dim; d++) {
          const diff = f32(headEmbedding[cur + d] - tailEmbedding[neg + d]);
          negDistSq = f32(negDistSq + f32(diff * diff));
        }
        // Zero distance (including the point itself): no update.
        if (!(negDistSq > 0)) continue;
        const push = repulsion(negDistSq, curve);
        if (!(push > 0)) continue;
        for (let d = 0; d < dim; d++) {
          const gradD = clip(push * (headEmbedding[cur + d] - tailEmbedding[neg + d]));
          headEmbedding[cur + d] += gradD * alpha;
        }
      }
    }
  }

  /** `runEpoch` for `dim === 2`: the same operations with the loops over d unrolled. */
  private runEpoch2d(n: number): void {
    const { headEmbedding, tailEmbedding, head, tail, epochsPerSample } = this;
    const { nTailVertices, moveOther, rng, curve, epochOfNextSample } = this;
    const nEdges = head.length;
    const f32 = Math.fround;
    const alpha = this.alphas[n];
    for (let e = 0; e < nEdges; e++) {
      if (!(epochsPerSample[e] > 0) || epochOfNextSample[e] > n) continue;

      const cur = head[e] * 2;
      const oth = tail[e] * 2;
      const dx = headEmbedding[cur] - tailEmbedding[oth];
      const dy = headEmbedding[cur + 1] - tailEmbedding[oth + 1];
      const fx = f32(dx);
      const fy = f32(dy);
      const distSq = f32(f32(fx * fx) + f32(fy * fy));
      const pull = distSq > 0 ? attraction(distSq, curve) : 0;
      const gx = clip(pull * dx);
      const gy = clip(pull * dy);
      headEmbedding[cur] += gx * alpha;
      headEmbedding[cur + 1] += gy * alpha;
      if (moveOther) {
        tailEmbedding[oth] += -gx * alpha;
        tailEmbedding[oth + 1] += -gy * alpha;
      }

      epochOfNextSample[e] += epochsPerSample[e];
      const nNeg = this.negativeSamples(e, n);
      for (let p = 0; p < nNeg; p++) {
        // The head is written back at every step: the tail can be the same array.
        const neg = Math.floor(rng() * nTailVertices) * 2;
        const nx = headEmbedding[cur] - tailEmbedding[neg];
        const ny = headEmbedding[cur + 1] - tailEmbedding[neg + 1];
        const hx = f32(nx);
        const hy = f32(ny);
        const negDistSq = f32(f32(hx * hx) + f32(hy * hy));
        if (!(negDistSq > 0)) continue;
        const push = repulsion(negDistSq, curve);
        if (!(push > 0)) continue;
        headEmbedding[cur] += clip(push * nx) * alpha;
        headEmbedding[cur + 1] += clip(push * ny) * alpha;
      }
    }
  }

  /** Number of negative samples edge `e` owes at epoch `n`, marked as drawn. */
  private negativeSamples(e: number, n: number): number {
    if (!(this.negativeSampleRate > 0)) return 0;
    const period = this.epochsPerNegativeSample[e];
    const count = Math.trunc((n - this.epochOfNextNegativeSample[e]) / period);
    if (count > 0) this.epochOfNextNegativeSample[e] += count * period;
    return count;
  }
}

/**
 * CPU SGD for fit(): umap-learn's sequential per-edge update on the symmetric
 * graph, moving both endpoints of each attractive edge (`move_other=True`).
 * Mutates and returns `embedding`.
 */
export function cpuSgd(
  embedding: Float32Array,
  graph: FuzzyGraph,
  epochsPerSample: ArrayLike<number>,
  nVertices: number,
  nComponents: number,
  nEpochs: number,
  params: CPUSgdParams,
  onProgress?: (epoch: number, nEpochs: number) => void,
  rng: () => number = Math.random
): Float32Array {
  new CpuSgdRun(
    embedding,
    embedding,
    graph.rows,
    graph.cols,
    epochsPerSample,
    nVertices,
    nComponents,
    nEpochs,
    params,
    true,
    rng
  ).runEpochs(nEpochs, onProgress);
  return embedding;
}
