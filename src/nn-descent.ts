import { makeRng } from './rng.js';
import type { KnnKernel } from './metric.js';

/**
 * A bounded variant of nearest-neighbor descent for training graphs. A forest
 * of randomized kd-trees supplies initial candidates. Each round expands
 * neighbors of neighbors from a snapshot of the previous graph. The high bit
 * marks new edges, so a path of two old edges is never evaluated twice.
 * Keeping each row independent makes the update deterministic on WebGPU.
 * @internal
 */
export interface DescentPlan {
  n: number;
  width: number;
  leaf: number;
  trees: number;
  rounds: number;
  /**
   * For each tree: a permutation of the rows, then each row's leaf offset.
   * With `trees` 0 (`refinementPlan`): the starting lists instead, row-major
   * `n × width`, distinct ids with the row itself first.
   */
  forest: Uint32Array;
  /** Varies the random candidates of a refinement. */
  salt: number;
}

/**
 * Build balanced partitions in place. Of several random features, split on
 * the one separating two sampled points most. This avoids projecting an
 * entire high-dimensional matrix at every level. Shuffle before partitioning
 * to separate ties, including constant features. Overlap the final two leaves
 * so even the last row has a full set of distinct candidates.
 * @internal
 */
export async function descentPlan(
  data: Float32Array,
  n: number,
  dim: number,
  k: number,
  seed: number,
  checkpoint: () => Promise<void>
): Promise<DescentPlan> {
  const width = Math.min(n, Math.max(k, 36));
  const leaf = Math.min(n, Math.max(width, 48));
  const trees = 5;
  const rounds = Math.max(5, Math.round(Math.log2(n) / 2));
  const forest = new Uint32Array(2 * trees * n);
  const rng = makeRng(seed);
  let deadline = performance.now() + 32;
  for (let t = 0; t < trees; t++) {
    const order = forest.subarray(2 * t * n, (2 * t + 1) * n);
    for (let i = 0; i < n; i++) {
      const j = Math.floor(rng() * (i + 1));
      order[i] = order[j];
      order[j] = i;
    }
    const stack = [0, n];
    while (stack.length) {
      const end = stack.pop()!;
      const start = stack.pop()!;
      if (end - start <= leaf) {
        for (let i = start; i < end; i++) {
          forest[(2 * t + 1) * n + order[i]] = Math.min(start, n - leaf);
        }
        continue;
      }
      const mid = start + Math.floor(Math.ceil((end - start) / leaf) / 2) * leaf;
      const a = order[start + Math.floor(rng() * (end - start))] * dim;
      const b = order[start + Math.floor(rng() * (end - start))] * dim;
      let axis = 0;
      let max = -1;
      for (let s = 0; s < 8; s++) {
        const d = Math.floor(rng() * dim);
        const diff = Math.abs(data[a + d] - data[b + d]);
        if (diff > max) {
          axis = d;
          max = diff;
        }
      }
      // Quickselect at the leaf boundary. Both cursors move on equal keys.
      let lo = start;
      let hi = end - 1;
      while (lo < hi) {
        const pivot = data[order[lo + Math.floor(rng() * (hi - lo + 1))] * dim + axis];
        let i = lo;
        let j = hi;
        while (i <= j) {
          while (data[order[i] * dim + axis] < pivot) i++;
          while (data[order[j] * dim + axis] > pivot) j--;
          if (i <= j) {
            const tmp = order[i];
            order[i++] = order[j];
            order[j--] = tmp;
          }
        }
        if (mid <= j) hi = j;
        else if (mid >= i) lo = i;
        else break;
      }
      stack.push(start, mid, mid, end);
      if (performance.now() >= deadline) {
        await checkpoint();
        deadline = performance.now() + 32;
      }
    }
  }
  return { n, width, leaf, trees, rounds, forest, salt: 0 };
}

/** Random candidates per row and round of a refinement; as in the shader. */
const ESCAPES = 4;

/** The `i`-th random candidate of row `q`; as `escape_id` in the shader. */
function escapeId(q: number, i: number, round: number, salt: number, n: number): number {
  let x = Math.imul(q, 0x9e3779b1) ^ (salt + Math.imul(round * ESCAPES + i, 0x85ebca6b));
  x = Math.imul(x ^ (x >>> 15), 0xc2b2ae35);
  x = Math.imul(x ^ (x >>> 13), 0x27d4eb2f);
  return ((x ^ (x >>> 16)) >>> 0) % n;
}

/** Salt of the random candidates of a refinement. @internal */
export function refinementSalt(seed: number): number {
  return Math.floor(makeRng(seed)() * 2 ** 32);
}

/**
 * A descent that starts from existing lists of the same points instead of a
 * forest: round 0 recomputes their distances, then each of `rounds` rounds
 * expands neighbors of neighbors, plus a few random candidates. With 0 rounds
 * the neighbors stay the same and are only sorted by their new distances.
 *
 * `lists` is row-major `n × listWidth`, each row starting with itself. Rows
 * wider than `width` are cut; narrower ones are completed with random ids.
 * @internal
 */
export function refinementPlan(
  lists: Int32Array,
  listWidth: number,
  n: number,
  width: number,
  rounds: number,
  seed: number
): DescentPlan {
  const salt = refinementSalt(seed);
  const forest = new Uint32Array(n * width);
  const kept = Math.min(width, listWidth);
  for (let q = 0; q < n; q++) {
    const base = q * width;
    for (let c = 0; c < kept; c++) forest[base + c] = lists[q * listWidth + c];
    for (let c = kept; c < width; c++) {
      let id = escapeId(q, c, 0, salt, n);
      for (let i = 0; i < c; i++) {
        if (forest[base + i] !== id) continue;
        id = (id + 1) % n;
        i = -1;
      }
      forest[base + c] = id;
    }
  }
  return { n, width, leaf: 0, trees: 0, rounds, forest, salt };
}

const INDEX = 0x7fffffff;
const NEW = 0x80000000;

// Both kernels add four interleaved sums in the order of `cpuKnn`, so the two
// CPU searches return the same distance for a pair. Terms are non-negative: a
// partial sum above `limit` proves the distance is too, and is returned as is.
const CHECK = 32;

type Distance = (x: Float32Array, a: number, b: number, dim: number, limit: number) => number;

const sqEuclidean: Distance = (x, a, b, dim, limit) => {
  const end = a + dim;
  const blocks = end - (dim & 3);
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  while (a < blocks) {
    const stop = Math.min(blocks, a + CHECK);
    for (; a < stop; a += 4, b += 4) {
      const d0 = x[a] - x[b];
      const d1 = x[a + 1] - x[b + 1];
      const d2 = x[a + 2] - x[b + 2];
      const d3 = x[a + 3] - x[b + 3];
      s0 += d0 * d0;
      s1 += d1 * d1;
      s2 += d2 * d2;
      s3 += d3 * d3;
    }
    const partial = s0 + s1 + (s2 + s3);
    if (partial > limit) return partial;
  }
  if (a < end) {
    const d0 = x[a] - x[b];
    s0 += d0 * d0;
  }
  if (a + 1 < end) {
    const d1 = x[a + 1] - x[b + 1];
    s1 += d1 * d1;
  }
  if (a + 2 < end) {
    const d2 = x[a + 2] - x[b + 2];
    s2 += d2 * d2;
  }
  return s0 + s1 + (s2 + s3);
};

const manhattan: Distance = (x, a, b, dim, limit) => {
  const end = a + dim;
  const blocks = end - (dim & 3);
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  while (a < blocks) {
    const stop = Math.min(blocks, a + CHECK);
    for (; a < stop; a += 4, b += 4) {
      s0 += Math.abs(x[a] - x[b]);
      s1 += Math.abs(x[a + 1] - x[b + 1]);
      s2 += Math.abs(x[a + 2] - x[b + 2]);
      s3 += Math.abs(x[a + 3] - x[b + 3]);
    }
    const partial = s0 + s1 + (s2 + s3);
    if (partial > limit) return partial;
  }
  if (a < end) s0 += Math.abs(x[a] - x[b]);
  if (a + 1 < end) s1 += Math.abs(x[a + 1] - x[b + 1]);
  if (a + 2 < end) s2 += Math.abs(x[a + 2] - x[b + 2]);
  return s0 + s1 + (s2 + s3);
};

/** CPU counterpart of the GPU descent kernel. @internal */
export async function cpuDescent(
  train: Float32Array,
  dim: number,
  k: number,
  kernel: KnnKernel,
  plan: DescentPlan,
  checkpoint: () => Promise<void>
) {
  const { n, width, leaf, trees, forest, rounds, salt } = plan;
  let prev = new Int32Array(n * width);
  let next = new Int32Array(n * width);
  const dists = new Float64Array(n * width).fill(Infinity);
  const seen = new Int32Array(n).fill(-1);
  const candidates = new Int32Array(Math.min(n, Math.max(trees * leaf, width * width + ESCAPES)));
  const distance = kernel === 'manhattan' ? manhattan : sqEuclidean;
  let deadline = performance.now() + 32;
  for (let r = 0; r <= rounds; r++) {
    let changes = 0;
    for (let q = 0; q < n; q++) {
      const base = q * width;
      const last = base + width - 1;
      const stamp = r * n + q;
      next[base] = q;
      dists[base] = 0;
      seen[q] = stamp;
      if (r > 0) {
        for (let i = base + 1; i <= last; i++) {
          const id = prev[i] & INDEX;
          next[i] = id;
          seen[id] = stamp;
        }
      }
      // Collect the row's distinct candidates, then compute their distances.
      let count = 0;
      if (r === 0 && trees === 0) {
        for (let i = base + 1; i <= last; i++) candidates[count++] = forest[i];
      } else if (r === 0) {
        for (let t = 0; t < trees; t++) {
          const offset = 2 * t * n + forest[(2 * t + 1) * n + q];
          for (let j = offset; j < offset + leaf; j++) {
            const id = forest[j];
            if (seen[id] === stamp) continue;
            seen[id] = stamp;
            candidates[count++] = id;
          }
        }
      } else {
        for (let i = base + 1; i <= last; i++) {
          const hop = prev[i];
          const row = (hop & INDEX) * width;
          for (let j = row + 1; j < row + width; j++) {
            const candidate = prev[j];
            if ((hop | candidate) >= 0) continue;
            const id = candidate & INDEX;
            if (seen[id] === stamp) continue;
            seen[id] = stamp;
            candidates[count++] = id;
          }
        }
        if (trees === 0) {
          for (let i = 0; i < ESCAPES; i++) {
            const id = escapeId(q, i, r, salt, n);
            if (seen[id] === stamp) continue;
            seen[id] = stamp;
            candidates[count++] = id;
          }
        }
      }
      for (let c = 0; c < count; c++) {
        const j = candidates[c];
        const worst = dists[last];
        const d = distance(train, q * dim, j * dim, dim, worst);
        if (d > worst || (d === worst && j >= (next[last] & INDEX))) continue;
        let p = last;
        while (p > base + 1) {
          if (dists[p - 1] < d || (dists[p - 1] === d && (next[p - 1] & INDEX) < j)) break;
          next[p] = next[p - 1];
          dists[p] = dists[p - 1];
          p--;
        }
        next[p] = j | NEW;
        dists[p] = d;
        changes++;
      }
      if ((q & 63) === 0 && performance.now() >= deadline) {
        await checkpoint();
        deadline = performance.now() + 32;
      }
    }
    [prev, next] = [next, prev];
    // A refinement still has random candidates to try, as on the GPU.
    if (changes === 0 && trees > 0) break;
  }
  const indices = new Int32Array(n * k);
  const raw = new Float64Array(n * k);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < k; c++) {
      indices[i * k + c] = prev[i * width + c] & INDEX;
      raw[i * k + c] = dists[i * width + c];
    }
  }
  return { indices, dists: raw };
}
