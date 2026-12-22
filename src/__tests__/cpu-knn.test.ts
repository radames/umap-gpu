/**
 * Exact k-NN on the CPU (`fallback/cpu-knn.ts`) and the backend selection of
 * `computeKnn` when WebGPU is absent (navigator.gpu is never installed here).
 */
import { describe, it, expect } from 'vitest';
import { cpuKnn } from '../fallback/cpu-knn';
import { AUTO_GPU_KNN_MIN_WORK, computeKnn, knnWork, resolveKnnBackend } from '../knn';
import { clusteredIntegers, euclidean, exactKnn, listRows, randomMatrix } from './test-helpers';

function rows(data: Float32Array, dim: number): Float32Array[] {
  const out: Float32Array[] = [];
  for (let i = 0; i < data.length / dim; i++) out.push(data.subarray(i * dim, (i + 1) * dim));
  return out;
}

/** Brute-force reference for queries that are not training rows: sorted by (distance, index). */
function exactQueryKnn(train: Float32Array[], queries: Float32Array[], k: number) {
  return queries.map((q) =>
    train
      .map((t, j) => ({ j, d: euclidean(q, t) }))
      .sort((a, b) => a.d - b.d || a.j - b.j)
      .slice(0, k)
  );
}

async function search(data: Float32Array, dim: number, k: number, queries?: Float32Array) {
  const n = data.length / dim;
  const r = await cpuKnn(data, n, dim, k, queries ?? null);
  const m = queries ? queries.length / dim : n;
  const indices: number[][] = [];
  const distances: number[][] = [];
  for (let i = 0; i < m; i++) {
    indices.push(Array.from(r.indices.subarray(i * k, (i + 1) * k)));
    distances.push(Array.from(r.dists.subarray(i * k, (i + 1) * k), Math.sqrt));
  }
  return { indices, distances };
}

describe('cpuKnn', () => {
  it.each([
    [1, 1],
    [2, 1],
    [2, 2],
    [3, 2],
    [50, 1],
    [50, 7],
    [50, 50],
    [300, 15],
  ])('n=%i, k=%i matches a sorted brute-force reference (self first)', async (n, k) => {
    for (const dim of [1, 3, 8, 37]) {
      const data = randomMatrix(n, dim, n * 100 + dim);
      const got = await search(data, dim, k);
      const ref = exactKnn(rows(data, dim), k);
      expect(got.indices).toEqual(ref.indices);
      got.distances.forEach((row, i) =>
        row.forEach((d, c) => expect(d).toBeCloseTo(ref.distances[i][c], 12))
      );
    }
  });

  it('lists each row itself first, at distance 0', async () => {
    const { indices, distances } = await search(randomMatrix(40, 5, 1), 5, 6);
    indices.forEach((row, i) => expect(row[0]).toBe(i));
    distances.forEach((row) => expect(row[0]).toBe(0));
  });

  it('breaks distance ties by the lower index, including for the last slot', async () => {
    // Points on a line at 0, 1, -1, 2, -2, ...: point 0's neighbors come in
    // pairs at equal distance.
    const xs = Float32Array.from([0, 1, -1, 2, -2, 3, -3]);
    const { indices, distances } = await search(xs, 1, 4);
    expect(indices[0]).toEqual([0, 1, 2, 3]);
    expect(distances[0]).toEqual([0, 1, 1, 2]);
    // Point 3 (x=2): 1 (x=1) and 5 (x=3) tie at 1; 0 (x=0) at 2.
    expect(indices[3]).toEqual([3, 1, 5, 0]);
  });

  it('keeps duplicates after the point itself, in index order', async () => {
    const dim = 3;
    const data = new Float32Array(5 * dim);
    data.fill(0.5, 0, 3 * dim); // rows 0, 1, 2 identical
    data.fill(2, 3 * dim); // rows 3, 4 identical
    const { indices, distances } = await search(data, dim, 3);
    expect(indices).toEqual([
      [0, 1, 2],
      [1, 0, 2],
      [2, 0, 1],
      [3, 4, 0],
      [4, 3, 0],
    ]);
    expect(distances[2]).toEqual([0, 0, 0]);
    expect(distances[3][1]).toBe(0);
  });

  it('the first k columns of a wider search are the search for k', async () => {
    const dim = 6;
    const data = randomMatrix(120, dim, 9);
    const wide = await cpuKnn(data, 120, dim, 30);
    const lists = {
      indices: wide.indices,
      distances: Float32Array.from(wide.dists, Math.sqrt),
      nRows: 120,
      k: 30,
      backend: 'cpu' as const,
    };
    const prefix = listRows(lists, 10);
    const narrow = await search(data, dim, 10);
    expect(prefix.indices.map((r) => Array.from(r))).toEqual(narrow.indices);
  });

  it('searches separate queries among the training rows', async () => {
    const dim = 5;
    const train = randomMatrix(80, dim, 3);
    const queries = randomMatrix(17, dim, 4);
    // A query equal to training row 12 finds it at distance 0.
    queries.set(train.subarray(12 * dim, 13 * dim), 5 * dim);
    for (const k of [1, 8, 80]) {
      const got = await search(train, dim, k, queries);
      const ref = exactQueryKnn(rows(train, dim), rows(queries, dim), k);
      expect(got.indices).toEqual(ref.map((r) => r.map((x) => x.j)));
      got.distances.forEach((row, i) =>
        row.forEach((d, c) => expect(d).toBeCloseTo(ref[i][c].d, 12))
      );
    }
    const { indices, distances } = await search(train, dim, 1, queries);
    expect(indices[5]).toEqual([12]);
    expect(distances[5]).toEqual([0]);
  });

  it.each(['sqeuclidean', 'manhattan'] as const)(
    '%s: stopping early on wide rows changes neither neighbors, distances nor ties',
    async (kernel) => {
      const n = 150;
      for (const dim of [32, 33, 64, 100, 301]) {
        const train = clusteredIntegers(n, dim, dim);
        const other = train.slice(20 * dim, 60 * dim);
        for (let c = 0; c < dim; c++) other[c] += 3;
        for (const queries of [null, other]) {
          for (const k of [2, 15, n]) {
            const got = await cpuKnn(train, n, dim, k, queries, undefined, kernel);
            const q = queries ?? train;
            for (let i = 0; i < q.length / dim; i++) {
              const ref = Array.from({ length: n }, (_, j) => {
                let d = 0;
                for (let c = 0; c < dim; c++) {
                  const diff = Math.abs(q[i * dim + c] - train[j * dim + c]);
                  d += kernel === 'manhattan' ? diff : diff * diff;
                }
                return { j, d };
              }).sort(
                (a, b) =>
                  (queries ? 0 : Number(b.j === i) - Number(a.j === i)) || a.d - b.d || a.j - b.j
              );
              const top = ref.slice(0, k);
              const row = [i * k, (i + 1) * k] as const;
              expect(Array.from(got.indices.subarray(...row))).toEqual(top.map((x) => x.j));
              expect(Array.from(got.dists.subarray(...row))).toEqual(top.map((x) => x.d));
            }
          }
        }
      }
    }
  );

  it('calls the checkpoint between blocks of rows and stops when it throws', async () => {
    const dim = 32;
    const n = 4000;
    const data = randomMatrix(n, dim, 11);
    let calls = 0;
    const run = cpuKnn(data, n, dim, 15, null, async () => {
      calls++;
      throw new Error('stop');
    });
    await expect(run).rejects.toThrow('stop');
    expect(calls).toBe(1);
  });
});

describe('computeKnn without WebGPU', () => {
  it('returns Euclidean distances and the row layout', async () => {
    const dim = 4;
    const data = randomMatrix(30, dim, 2);
    const r = await computeKnn({ train: data, n: 30, dim, k: 5, backend: 'auto' });
    expect(r).toMatchObject({ nRows: 30, k: 5, backend: 'cpu' });
    expect(r.indices).toBeInstanceOf(Int32Array);
    const ref = exactKnn(rows(data, dim), 5);
    const { indices, distances } = listRows(r, 5);
    expect(indices.map((x) => Array.from(x))).toEqual(ref.indices);
    distances.forEach((row, i) =>
      row.forEach((d, c) => expect(d).toBeCloseTo(ref.distances[i][c], 6))
    );
  });

  it('rejects a k outside [1, n]', async () => {
    const data = randomMatrix(4, 2, 1);
    for (const k of [0, 5, 1.5]) {
      await expect(computeKnn({ train: data, n: 4, dim: 2, k, backend: 'cpu' })).rejects.toThrow(
        /k-NN size must be an integer in \[1, 4\]/
      );
    }
  });

  it("'auto' resolves to the CPU without WebGPU, whatever the size", () => {
    expect(resolveKnnBackend('auto', 1e15)).toBe('cpu');
    expect(resolveKnnBackend('cpu', 1e15)).toBe('cpu');
    expect(resolveKnnBackend('gpu', 1)).toBe('gpu');
    expect(resolveKnnBackend('auto', 1e15, 1e6)).toBe('cpu');
    expect(resolveKnnBackend('gpu', 1, 1)).toBe('gpu');
  });

  it("'gpu' fails with a clear error", async () => {
    const data = randomMatrix(10, 2, 1);
    await expect(computeKnn({ train: data, n: 10, dim: 2, k: 3, backend: 'gpu' })).rejects.toThrow(
      /backend 'gpu' was requested but WebGPU failed: .*navigator\.gpu is missing/
    );
  });

  it('counts the work of a search', () => {
    expect(knnWork(2000, 32, null)).toBe(((2000 * 1999) / 2) * 32);
    expect(knnWork(2000, 32, 10)).toBe(10 * 2000 * 32);
    // The documented example: 2,000 points of 32 dimensions reach the threshold.
    expect(knnWork(2000, 32, null)).toBeGreaterThanOrEqual(AUTO_GPU_KNN_MIN_WORK);
    expect(knnWork(1000, 32, null)).toBeLessThan(AUTO_GPU_KNN_MIN_WORK);
  });

  it('an abort stops a long CPU search with an AbortError', async () => {
    const dim = 32;
    const n = 4000;
    const data = randomMatrix(n, dim, 5);
    const controller = new AbortController();
    setTimeout(() => controller.abort(), 0);
    const started = performance.now();
    await expect(
      computeKnn({ train: data, n, dim, k: 15, backend: 'cpu', signal: controller.signal })
    ).rejects.toMatchObject({ name: 'AbortError' });
    // The full search takes several hundred ms; the abort lands at the first checkpoint.
    expect(performance.now() - started).toBeLessThan(250);
  });

  it('an already aborted signal stops before any work', async () => {
    const controller = new AbortController();
    controller.abort();
    await expect(
      computeKnn({
        train: randomMatrix(10, 2, 1),
        n: 10,
        dim: 2,
        k: 3,
        backend: 'cpu',
        signal: controller.signal,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
  });
});
