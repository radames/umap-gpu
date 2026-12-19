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

  constructor(
    readonly headEmbedding: Float32Array,
    private readonly tailEmbedding: Float32Array,
    private readonly head: Uint32Array,
    private readonly tail: Uint32Array,
    private readonly epochsPerSample: ArrayLike<number>,
    private readonly nTailVertices: number,
    private readonly dim: number,
    readonly nEpochs: number,
    private readonly params: CPUSgdParams,
    private readonly moveOther: boolean,
    private readonly rng: () => number
  ) {
    const { negativeSampleRate = 5, learningRate = 1.0 } = params;
    const nEdges = head.length;
    this.epochOfNextSample = Float64Array.from(epochsPerSample);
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
    const { a, b, gamma = 1.0, negativeSampleRate = 5 } = this.params;
    const {
      headEmbedding,
      tailEmbedding,
      head,
      tail,
      epochsPerSample,
      nTailVertices,
      dim,
      nEpochs,
      moveOther,
      rng,
      epochOfNextSample,
      epochsPerNegativeSample,
      epochOfNextNegativeSample,
      alphas,
    } = this;
    const nEdges = head.length;
    const f32 = Math.fround;
    const end = Math.min(nEpochs, this.epoch + Math.max(0, Math.floor(count)));
    const start = this.epoch;

    for (let n = this.epoch; n < end; n++) {
      const alpha = alphas[n];
      for (let e = 0; e < nEdges; e++) {
        // Edges with no weight (epochs_per_sample == -1) never fire; umap-learn
        // removes them before optimizing.
        if (!(epochsPerSample[e] > 0) || epochOfNextSample[e] > n) continue;

        const j = head[e];
        const k = tail[e];
        const cur = j * dim;
        const oth = k * dim;

        // rdist in float32, as in umap-learn.
        let distSq = 0;
        for (let d = 0; d < dim; d++) {
          const diff = f32(headEmbedding[cur + d] - tailEmbedding[oth + d]);
          distSq = f32(distSq + f32(diff * diff));
        }
        let gradCoeff = 0;
        if (distSq > 0) {
          gradCoeff = -2 * a * b * Math.pow(distSq, b - 1);
          gradCoeff /= a * Math.pow(distSq, b) + 1;
        }
        for (let d = 0; d < dim; d++) {
          const gradD = clip(gradCoeff * (headEmbedding[cur + d] - tailEmbedding[oth + d]));
          headEmbedding[cur + d] += gradD * alpha;
          if (moveOther) tailEmbedding[oth + d] += -gradD * alpha;
        }

        epochOfNextSample[e] += epochsPerSample[e];

        const nNeg =
          negativeSampleRate > 0
            ? Math.trunc((n - epochOfNextNegativeSample[e]) / epochsPerNegativeSample[e])
            : 0;
        for (let p = 0; p < nNeg; p++) {
          const kk = Math.floor(rng() * nTailVertices);
          const neg = kk * dim;
          let negDistSq = 0;
          for (let d = 0; d < dim; d++) {
            const diff = f32(headEmbedding[cur + d] - tailEmbedding[neg + d]);
            negDistSq = f32(negDistSq + f32(diff * diff));
          }
          // Zero distance (including the point itself): no update.
          if (!(negDistSq > 0)) continue;
          let coeff = 2 * gamma * b;
          coeff /= (0.001 + negDistSq) * (a * Math.pow(negDistSq, b) + 1);
          if (!(coeff > 0)) continue;
          for (let d = 0; d < dim; d++) {
            const gradD = clip(coeff * (headEmbedding[cur + d] - tailEmbedding[neg + d]));
            headEmbedding[cur + d] += gradD * alpha;
          }
        }
        if (nNeg > 0) epochOfNextNegativeSample[e] += nNeg * epochsPerNegativeSample[e];
      }
      this.epoch = n + 1;
      if (onEpoch?.(n, nEpochs) === false) break;
    }
    return this.epoch - start;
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

/**
 * CPU SGD for UMAP.transform(): optimizes only the new-point embeddings
 * (`move_other=False`). The training embedding is read-only; attraction pulls
 * new points toward their training neighbors, and repulsion pushes them away
 * from random training points. The caller passes umap-learn's transform
 * learning rate (`learning_rate / 4`) in `params.learningRate`.
 *
 * @param embeddingNew   - New-point embeddings to optimize [nNew × nComponents]
 * @param embeddingTrain - Fixed training embeddings [nTrain × nComponents]
 * @param graph          - Bipartite graph: rows=new-point indices, cols=training-point indices
 * @param epochsPerSample - Per-edge epoch sampling schedule
 * @param nNew           - Number of new points
 * @param nTrain         - Number of training points
 * @param nComponents    - Embedding dimensionality
 * @param nEpochs        - Number of optimization epochs
 * @param params         - UMAP curve and optimizer parameters
 */
export function cpuSgdTransform(
  embeddingNew: Float32Array,
  embeddingTrain: Float32Array,
  graph: FuzzyGraph,
  epochsPerSample: ArrayLike<number>,
  nNew: number,
  nTrain: number,
  nComponents: number,
  nEpochs: number,
  params: CPUSgdParams,
  onProgress?: (epoch: number, nEpochs: number) => void,
  rng: () => number = Math.random
): Float32Array {
  void nNew;
  new CpuSgdRun(
    embeddingNew,
    embeddingTrain,
    graph.rows,
    graph.cols,
    epochsPerSample,
    nTrain,
    nComponents,
    nEpochs,
    params,
    false,
    rng
  ).runEpochs(nEpochs, onProgress);
  return embeddingNew;
}
