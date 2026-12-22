/**
 * Input-space metrics of the k-NN search, with umap-learn's definitions
 * (`umap/distances.py`, 0.6.1).
 *
 * The searches (`fallback/cpu-knn.ts`, `gpu/shaders/knn.wgsl`) have two
 * distance loops, squared Euclidean and Manhattan. Cosine and correlation are
 * reduced to the squared Euclidean one: each row is centred (correlation)
 * and scaled to unit length, and for unit vectors `|x - y|² / 2 = 1 - cos`.
 * The order of the neighbors is the same, and computing the distance from the
 * squared difference avoids the cancellation of `1 - dot` for near neighbors.
 */

/**
 * Distance between input points, used by the k-NN search (umap-learn's
 * `metric`; the embedding itself is always Euclidean):
 * - `'euclidean'` (default) — straight-line distance;
 * - `'cosine'` — `1 - cos θ`, the angle between the vectors regardless of
 *   their length, in [0, 2]. A zero vector is at distance 1 from every
 *   non-zero vector and 0 from another zero vector, as in umap-learn;
 * - `'correlation'` — `1 - r` (Pearson correlation between the two rows):
 *   cosine after subtracting each row's mean. Constant rows behave like zero
 *   vectors under cosine;
 * - `'manhattan'` — sum of absolute differences (L1).
 */
export type UMAPMetric = 'euclidean' | 'cosine' | 'correlation' | 'manhattan';

/** Every accepted metric. @internal */
export const METRICS: readonly UMAPMetric[] = ['euclidean', 'cosine', 'correlation', 'manhattan'];

/**
 * Distance loop of a search: sum of squared differences, or of absolute
 * differences.
 *
 * @internal
 */
export type KnnKernel = 'sqeuclidean' | 'manhattan';

/** The loop that searches `metric`. @internal */
export function kernelOf(metric: UMAPMetric): KnnKernel {
  return metric === 'manhattan' ? 'manhattan' : 'sqeuclidean';
}

/** True for the metrics searched on unit rows (`angularRows`). @internal */
export function isAngular(metric: UMAPMetric): boolean {
  return metric === 'cosine' || metric === 'correlation';
}

/**
 * The metric's distances (float32) from what the search's kernel returned.
 *
 * @internal
 */
export function kernelToDistance(raw: ArrayLike<number>, metric: UMAPMetric): Float32Array {
  // GPU readback arrays are private to this search. Convert them in place.
  const out = raw instanceof Float32Array ? raw : new Float32Array(raw.length);
  if (metric === 'euclidean') {
    for (let i = 0; i < out.length; i++) out[i] = Math.sqrt(raw[i]);
  } else if (metric === 'manhattan') {
    if (out !== raw) out.set(raw);
  } else {
    // Unit rows: |x - y|² / 2 = 1 - cos.
    for (let i = 0; i < out.length; i++) out[i] = raw[i] / 2;
  }
  return out;
}

/**
 * What `kernelToDistance` does, for the shaders: nothing (0), square root (1)
 * or half (2).
 *
 * @internal
 */
export type DistanceConversion = 0 | 1 | 2;

/** @internal */
export function distanceConversion(metric: UMAPMetric): DistanceConversion {
  if (metric === 'manhattan') return 0;
  return metric === 'euclidean' ? 1 : 2;
}

/** A row-major matrix of `n` rows. @internal */
export interface RowSet {
  data: Float32Array;
  n: number;
}

/**
 * Rows for a cosine (`centre` false) or correlation (`centre` true) search
 * through the squared Euclidean kernel.
 *
 * Each row is centred on its mean (correlation), then divided by its norm,
 * in float64, and stored in float32. A row with zero norm (a zero vector, or
 * a constant row under correlation) becomes the unit vector of an extra
 * column, which the other rows leave at 0, so that `|x - y|² / 2` gives
 * umap-learn's values: 0 between two such rows, 1 between one of them and
 * any other row. The extra column is only added when some row of any of
 * `sets` needs it (the training and query sets must share it).
 *
 * Returns one matrix per set, with `stride` floats per row: the width
 * rounded up to a multiple of `align` with zeros, which do not change the
 * distances.
 *
 * @internal
 */
export function angularRows(
  sets: RowSet[],
  dim: number,
  centre: boolean,
  align: number
): { rows: Float32Array[]; stride: number } {
  // First pass: each row's mean and norm, to know whether the extra column
  // is needed before writing any row.
  let anyZero = false;
  const stats = sets.map(({ data, n }) => {
    const mean = new Float64Array(n);
    const norm = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const o = i * dim;
      let mu = 0;
      if (centre) {
        for (let c = 0; c < dim; c++) mu += data[o + c];
        mu /= dim;
      }
      let s = 0;
      for (let c = 0; c < dim; c++) {
        const v = data[o + c] - mu;
        s += v * v;
      }
      mean[i] = mu;
      norm[i] = Math.sqrt(s);
      if (s === 0) anyZero = true;
    }
    return { mean, norm };
  });

  const width = dim + (anyZero ? 1 : 0);
  const stride = Math.ceil(width / align) * align;
  const rows = sets.map(({ data, n }, s) => {
    const { mean, norm } = stats[s];
    const out = new Float32Array(n * stride);
    for (let i = 0; i < n; i++) {
      const o = i * dim;
      const w = i * stride;
      const nrm = norm[i];
      if (nrm === 0) {
        out[w + dim] = 1;
        continue;
      }
      const mu = mean[i];
      for (let c = 0; c < dim; c++) out[w + c] = (data[o + c] - mu) / nrm;
    }
    return out;
  });
  return { rows, stride };
}

/**
 * Distance between two rows under `metric`, in float64, as umap-learn's
 * `umap/distances.py` defines it (including its zero-norm cases). A
 * reference for the searches, and what the spectral initialisation uses
 * between component centroids.
 *
 * @internal
 */
export function metricDistance(
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  metric: UMAPMetric
): number {
  const dim = x.length;
  if (metric === 'euclidean') {
    let s = 0;
    for (let i = 0; i < dim; i++) s += (x[i] - y[i]) ** 2;
    return Math.sqrt(s);
  }
  if (metric === 'manhattan') {
    let s = 0;
    for (let i = 0; i < dim; i++) s += Math.abs(x[i] - y[i]);
    return s;
  }
  let mx = 0;
  let my = 0;
  if (metric === 'correlation') {
    for (let i = 0; i < dim; i++) {
      mx += x[i];
      my += y[i];
    }
    mx /= dim;
    my /= dim;
  }
  let dot = 0;
  let nx = 0;
  let ny = 0;
  for (let i = 0; i < dim; i++) {
    const a = x[i] - mx;
    const b = y[i] - my;
    dot += a * b;
    nx += a * a;
    ny += b * b;
  }
  if (nx === 0 && ny === 0) return 0;
  if (nx === 0 || ny === 0) return 1;
  return 1 - dot / Math.sqrt(nx * ny);
}
