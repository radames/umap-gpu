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
  // For each tree: a permutation of the rows, then each row's leaf offset.
  forest: Uint32Array;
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
  return { n, width, leaf, trees, rounds, forest };
}

const INDEX = 0x7fffffff;
const NEW = 0x80000000;

/** CPU counterpart of the GPU descent kernel. @internal */
export async function cpuDescent(
  train: Float32Array,
  dim: number,
  k: number,
  kernel: KnnKernel,
  plan: DescentPlan,
  checkpoint: () => Promise<void>
) {
  const { n, width, leaf, trees, forest, rounds } = plan;
  let prev = new Int32Array(n * width);
  let next = new Int32Array(n * width);
  const dists = new Float64Array(n * width).fill(Infinity);
  const seen = new Int32Array(n).fill(-1);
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
      const offer = (j: number) => {
        if (seen[j] === stamp) return;
        seen[j] = stamp;
        const a = q * dim;
        const b = j * dim;
        let d = 0;
        if (kernel === 'manhattan') {
          for (let c = 0; c < dim; c++) d += Math.abs(train[a + c] - train[b + c]);
        } else {
          for (let c = 0; c < dim; c++) {
            const delta = train[a + c] - train[b + c];
            d += delta * delta;
          }
        }
        if (d > dists[last] || (d === dists[last] && j >= (next[last] & INDEX))) return;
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
      };
      if (r === 0) {
        for (let t = 0; t < trees; t++) {
          const offset = 2 * t * n + forest[(2 * t + 1) * n + q];
          for (let j = 0; j < leaf; j++) offer(forest[offset + j]);
        }
      } else {
        for (let i = base + 1; i <= last; i++) {
          const hop = prev[i];
          const row = (hop & INDEX) * width;
          for (let j = row + 1; j < row + width; j++) {
            const candidate = prev[j];
            if ((hop | candidate) < 0) offer(candidate & INDEX);
          }
        }
      }
      if ((q & 63) === 0 && performance.now() >= deadline) {
        await checkpoint();
        deadline = performance.now() + 32;
      }
    }
    [prev, next] = [next, prev];
    if (changes === 0) break;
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
