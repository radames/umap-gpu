/**
 * Exact k-nearest neighbors by brute force on the CPU: every query is compared
 * with every training row, so the cost is O(nQueries · nTrain · dim).
 *
 * Output convention (shared with `gpu/knn.ts`): row `i` of the result is
 * `[i * k, (i + 1) * k)`. Without separate queries each training row gets
 * itself at column 0, distance 0, then its `k - 1` nearest other rows; with
 * queries, the `k` nearest training rows. Entries are sorted by (distance,
 * index): of equal distances the lower index comes first, and wins the last
 * slot. Distances are what the kernel sums (squared Euclidean or Manhattan,
 * see `KnnKernel`), accumulated in float64.
 *
 * @internal
 */
import type { KnnKernel } from '../metric.js';

/** k-NN lists, row-major `nQueries × k`. @internal */
export interface CpuKnnResult {
  indices: Int32Array;
  /** Squared Euclidean distances, or Manhattan distances (see `cpuKnn`'s `kernel`). */
  dists: Float64Array;
}

/**
 * Called between blocks of rows (about every `CHUNK_MS`), so that the caller
 * can yield to the event loop and check for cancellation.
 */
export type Checkpoint = () => Promise<void>;

/** Milliseconds of work between two checkpoints. */
const CHUNK_MS = 50;

/** Coordinates summed between two early-exit checks; a multiple of 4. */
const CHECK_EVERY = 32;

/**
 * Exact k-NN of `queries` (`m × dim`, row-major) among `train` (`n × dim`).
 * With `queries` null, the queries are the training rows and each one lists
 * itself first. Requires `1 <= k <= n`. `kernel` is the distance summed
 * over the coordinates: squared differences (default) or absolute ones.
 *
 * @internal
 */
export async function cpuKnn(
  train: Float32Array,
  n: number,
  dim: number,
  k: number,
  queries: Float32Array | null = null,
  checkpoint?: Checkpoint,
  kernel: KnnKernel = 'sqeuclidean'
): Promise<CpuKnnResult> {
  const selfFirst = queries === null;
  const m = selfFirst ? n : queries.length / dim;
  // Rows zero-padded to a multiple of 4 floats, so that the distance loop has
  // no remainder.
  const stride = Math.ceil(dim / 4) * 4;
  const X = padRows(train, n, dim, stride);
  const Q = selfFirst ? X : padRows(queries, m, dim, stride);
  const indices = new Int32Array(m * k);
  const sq = new Float64Array(m * k);
  const first = selfFirst ? 1 : 0;
  // Slots per row filled by the search.
  const kk = k - first;
  if (selfFirst) for (let i = 0; i < m; i++) indices[i * k] = i;
  if (kk <= 0) return { indices, dists: sq };

  // Entries filled so far per row, and the row's largest kept distance once
  // full (Infinity until then).
  const counts = new Int32Array(m);
  const worst = new Float64Array(m).fill(Infinity);

  // Rows receive their candidates in ascending index order, and an entry only
  // moves in front of strictly larger distances, so equal distances stay in
  // index order; a candidate equal to the current worst is not admitted.
  const offer = (row: number, d: number, j: number): void => {
    const base = row * k + first;
    const c = counts[row];
    let p = c < kk ? c : kk - 1;
    while (p > 0 && sq[base + p - 1] > d) {
      sq[base + p] = sq[base + p - 1];
      indices[base + p] = indices[base + p - 1];
      p--;
    }
    sq[base + p] = d;
    indices[base + p] = j;
    if (c < kk) counts[row] = c + 1;
    if (c + 1 >= kk) worst[row] = sq[base + kk - 1];
  };

  const sqEuclidean = (a: number, b: number): number => {
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    for (let c = 0; c < stride; c += 4) {
      const d0 = Q[a + c] - X[b + c];
      const d1 = Q[a + c + 1] - X[b + c + 1];
      const d2 = Q[a + c + 2] - X[b + c + 2];
      const d3 = Q[a + c + 3] - X[b + c + 3];
      s0 += d0 * d0;
      s1 += d1 * d1;
      s2 += d2 * d2;
      s3 += d3 * d3;
    }
    return s0 + s1 + (s2 + s3);
  };

  const manhattan = (a: number, b: number): number => {
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    for (let c = 0; c < stride; c += 4) {
      s0 += Math.abs(Q[a + c] - X[b + c]);
      s1 += Math.abs(Q[a + c + 1] - X[b + c + 1]);
      s2 += Math.abs(Q[a + c + 2] - X[b + c + 2]);
      s3 += Math.abs(Q[a + c + 3] - X[b + c + 3]);
    }
    return s0 + s1 + (s2 + s3);
  };

  // The same sums for wide rows, giving up early: they return the distance if
  // it is below `limit`, and otherwise some value >= `limit`. The terms are
  // never negative and rounding is monotonic, so once a partial sum reaches
  // `limit` the full sum would too.
  const sqEuclideanUpTo = (a: number, b: number, limit: number): number => {
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    let c = 0;
    for (;;) {
      const end = Math.min(c + CHECK_EVERY, stride);
      for (; c < end; c += 4) {
        const d0 = Q[a + c] - X[b + c];
        const d1 = Q[a + c + 1] - X[b + c + 1];
        const d2 = Q[a + c + 2] - X[b + c + 2];
        const d3 = Q[a + c + 3] - X[b + c + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
      }
      const s = s0 + s1 + (s2 + s3);
      if (c === stride || s >= limit) return s;
    }
  };

  const manhattanUpTo = (a: number, b: number, limit: number): number => {
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    let c = 0;
    for (;;) {
      const end = Math.min(c + CHECK_EVERY, stride);
      for (; c < end; c += 4) {
        s0 += Math.abs(Q[a + c] - X[b + c]);
        s1 += Math.abs(Q[a + c + 1] - X[b + c + 1]);
        s2 += Math.abs(Q[a + c + 2] - X[b + c + 2]);
        s3 += Math.abs(Q[a + c + 3] - X[b + c + 3]);
      }
      const s = s0 + s1 + (s2 + s3);
      if (c === stride || s >= limit) return s;
    }
  };

  const dist = kernel === 'manhattan' ? manhattan : sqEuclidean;
  const distUpTo = kernel === 'manhattan' ? manhattanUpTo : sqEuclideanUpTo;
  // Narrower rows have nothing to skip, and the plain loops are faster.
  const wide = stride > CHECK_EVERY;

  // Rows [from, ...) until `until` (a performance.now() deadline); returns the
  // next row. Synchronous, so the engine optimizes it as a plain loop.
  const scan = (from: number, until: number): number => {
    let i = from;
    while (i < m) {
      const a = i * stride;
      if (selfFirst) {
        // d(i, j) = d(j, i): each pair is computed once and offered to both
        // rows. Row j receives i < j during the passes of rows 0..j-1, in
        // ascending order, then j + 1..n-1 during its own pass, so every row
        // still sees its candidates in ascending index order.
        if (wide) {
          for (let j = i + 1; j < n; j++) {
            const d = distUpTo(a, j * stride, Math.max(worst[i], worst[j]));
            if (d < worst[i]) offer(i, d, j);
            if (d < worst[j]) offer(j, d, i);
          }
        } else {
          for (let j = i + 1; j < n; j++) {
            const d = dist(a, j * stride);
            if (d < worst[i]) offer(i, d, j);
            if (d < worst[j]) offer(j, d, i);
          }
        }
      } else {
        for (let j = 0; j < n; j++) {
          const d = wide ? distUpTo(a, j * stride, worst[i]) : dist(a, j * stride);
          if (d < worst[i]) offer(i, d, j);
        }
      }
      i++;
      if (performance.now() >= until) break;
    }
    return i;
  };

  if (!checkpoint) {
    scan(0, Infinity);
  } else {
    for (let i = 0; i < m;) {
      i = scan(i, performance.now() + CHUNK_MS);
      if (i < m) await checkpoint();
    }
  }
  return { indices, dists: sq };
}

function padRows(data: Float32Array, n: number, dim: number, stride: number): Float32Array {
  if (stride === dim) return data;
  const out = new Float32Array(n * stride);
  for (let i = 0; i < n; i++) out.set(data.subarray(i * dim, (i + 1) * dim), i * stride);
  return out;
}
