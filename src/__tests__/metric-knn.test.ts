/**
 * The `metric` option of the exact k-NN search on the CPU (`computeKnn` with
 * `backend: 'cpu'`; navigator.gpu is never installed here): cosine and
 * correlation through unit rows, Manhattan through its own loop, against a
 * float64 brute-force reference with umap-learn's definitions.
 */
import { describe, it, expect } from 'vitest';
import { computeKnn, listRows } from '../knn';
import { angularRows, metricDistance, METRICS, type UMAPMetric } from '../metric';
import { makeRng } from '../rng';

function randomMatrix(n: number, dim: number, seed: number): Float32Array {
  const rng = makeRng(seed);
  const out = new Float32Array(n * dim);
  for (let i = 0; i < out.length; i++) out[i] = rng() * 2 - 1;
  return out;
}

function rowAt(data: Float32Array, dim: number, i: number): Float32Array {
  return data.subarray(i * dim, (i + 1) * dim);
}

/**
 * Brute-force reference in umap-learn's convention: sorted by (distance,
 * index), and without `queries` each row lists itself first at distance 0.
 */
function reference(
  train: Float32Array,
  dim: number,
  k: number,
  metric: UMAPMetric,
  queries?: Float32Array
): { indices: number[][]; distances: number[][] } {
  const n = train.length / dim;
  const m = queries ? queries.length / dim : n;
  const indices: number[][] = [];
  const distances: number[][] = [];
  for (let i = 0; i < m; i++) {
    const q = rowAt(queries ?? train, dim, i);
    const all = [];
    for (let j = 0; j < n; j++) {
      if (!queries && j === i) continue;
      all.push({ j, d: metricDistance(q, rowAt(train, dim, j), metric) });
    }
    all.sort((a, b) => a.d - b.d || a.j - b.j);
    const top = queries ? all.slice(0, k) : [{ j: i, d: 0 }, ...all.slice(0, k - 1)];
    indices.push(top.map((x) => x.j));
    distances.push(top.map((x) => x.d));
  }
  return { indices, distances };
}

/** Absolute error of the searched distances: unit rows in float32 for cosine and correlation. */
const TOL: Record<UMAPMetric, number> = {
  euclidean: 1e-6,
  cosine: 1e-6,
  correlation: 1e-6,
  manhattan: 1e-5,
};

/**
 * Same lists as the reference, except that two neighbors whose reference
 * distances are within the metric's tolerance may come in either order.
 */
function expectLists(
  got: Awaited<ReturnType<typeof computeKnn>>,
  ref: { indices: number[][]; distances: number[][] },
  metric: UMAPMetric,
  train: Float32Array,
  dim: number,
  queries?: Float32Array
): void {
  const { k } = got;
  const tol = TOL[metric];
  ref.indices.forEach((row, i) => {
    for (let c = 0; c < k; c++) {
      const j = got.indices[i * k + c];
      expect(Math.abs(got.distances[i * k + c] - ref.distances[i][c])).toBeLessThan(tol);
      if (j === row[c]) continue;
      // A swap: the neighbor found is (nearly) as far as the reference's.
      const q = rowAt(queries ?? train, dim, i);
      const d = j === i && !queries ? 0 : metricDistance(q, rowAt(train, dim, j), metric);
      expect(Math.abs(d - ref.distances[i][c])).toBeLessThan(2 * tol);
    }
    expect(new Set(got.indices.subarray(i * k, (i + 1) * k)).size).toBe(k);
  });
}

async function knn(
  train: Float32Array,
  dim: number,
  k: number,
  metric: UMAPMetric,
  queries?: Float32Array
) {
  return computeKnn({ train, n: train.length / dim, dim, k, queries, backend: 'cpu', metric });
}

describe.each(METRICS)('k-NN with metric %s (CPU)', (metric) => {
  it.each([
    [2, 1],
    [3, 2],
    [50, 1],
    [50, 7],
    [50, 50],
    [300, 15],
  ])('n=%i, k=%i matches a float64 brute-force reference (self first)', async (n, k) => {
    for (const dim of [1, 3, 8, 37]) {
      // One-dimensional angular rows are all ±1: many exact ties, which the
      // reference breaks by index as the search does.
      const data = randomMatrix(n, dim, n * 100 + dim);
      const got = await knn(data, dim, k, metric);
      expect(got).toMatchObject({ nRows: n, k, backend: 'cpu' });
      expectLists(got, reference(data, dim, k, metric), metric, data, dim);
      for (let i = 0; i < n; i++) {
        expect(got.indices[i * k]).toBe(i);
        expect(got.distances[i * k]).toBe(0);
      }
    }
  });

  it('breaks ties by the lower index and keeps duplicates after the point itself', async () => {
    // Rows 0-2 identical, rows 3-4 identical, row 5 different from both.
    const dim = 4;
    const data = Float32Array.from([
      ...[1, 2, 3, 4],
      ...[1, 2, 3, 4],
      ...[1, 2, 3, 4],
      ...[-1, 0.5, 2, -3],
      ...[-1, 0.5, 2, -3],
      ...[4, -2, 0, 1],
    ]);
    const got = listRows(await knn(data, dim, 3, metric), 3);
    expect(got.indices.map((r) => Array.from(r))).toEqual([
      [0, 1, 2],
      [1, 0, 2],
      [2, 0, 1],
      [3, 4, expect.any(Number)],
      [4, 3, expect.any(Number)],
      expect.any(Array),
    ]);
    expect(Array.from(got.distances[2])).toEqual([0, 0, 0]);
    expect(got.distances[3][1]).toBe(0);
  });

  it('flat input: every row at distance 0, in index order after the row itself', async () => {
    const dim = 5;
    const n = 6;
    for (const value of [0, 0.25, -3]) {
      const got = listRows(await knn(new Float32Array(n * dim).fill(value), dim, n, metric), n);
      for (let i = 0; i < n; i++) {
        const others = Array.from({ length: n }, (_, j) => j).filter((j) => j !== i);
        expect(Array.from(got.indices[i])).toEqual([i, ...others]);
        expect(Array.from(got.distances[i])).toEqual(new Array(n).fill(0));
      }
    }
  });

  it('the first k columns of a wider search are the search for k', async () => {
    const dim = 6;
    const data = randomMatrix(120, dim, 9);
    const wide = await knn(data, dim, 30, metric);
    const narrow = await knn(data, dim, 10, metric);
    const prefix = listRows(wide, 10);
    expect(prefix.indices.map((r) => Array.from(r))).toEqual(
      listRows(narrow, 10).indices.map((r) => Array.from(r))
    );
    expect(prefix.distances.map((r) => Array.from(r))).toEqual(
      listRows(narrow, 10).distances.map((r) => Array.from(r))
    );
  });

  it('searches separate queries among the training rows, k = 1 to n', async () => {
    const dim = 5;
    const train = randomMatrix(80, dim, 3);
    const queries = randomMatrix(17, dim, 4);
    queries.set(rowAt(train, dim, 12), 5 * dim);
    for (const k of [1, 8, 80]) {
      const got = await knn(train, dim, k, metric, queries);
      expect(got).toMatchObject({ nRows: 17, k });
      expectLists(got, reference(train, dim, k, metric, queries), metric, train, dim, queries);
    }
    const one = await knn(train, dim, 1, metric, queries);
    expect(one.indices[5]).toBe(12);
    expect(one.distances[5]).toBe(0);
  });

  it('is deterministic', async () => {
    const data = randomMatrix(200, 9, 5);
    const a = await knn(data, 9, 12, metric);
    const b = await knn(data, 9, 12, metric);
    expect(Array.from(b.indices)).toEqual(Array.from(a.indices));
    expect(Array.from(b.distances)).toEqual(Array.from(a.distances));
  });
});

describe('cosine and correlation: rows without a direction', () => {
  it.each(['cosine', 'correlation'] as const)(
    '%s: degenerate rows are 0 apart and 1 from every other row',
    async (metric) => {
      const dim = 4;
      // Degenerate: zero rows (and, under correlation, constant rows).
      const degenerate = metric === 'cosine' ? [0, 0, 0, 0] : [2, 2, 2, 2];
      const data = Float32Array.from([
        ...[1, 2, 3, 5],
        ...[0, 0, 0, 0],
        ...[-1, 2, 0.5, 1],
        ...degenerate,
        ...[3, -1, 2, 2],
      ]);
      const n = 5;
      const got = listRows(await knn(data, dim, n, metric), n);
      // Row 1 and row 3: each other at 0, then the others at 1.
      for (const [i, twin] of [
        [1, 3],
        [3, 1],
      ]) {
        expect(Array.from(got.indices[i].subarray(0, 2))).toEqual([i, twin]);
        expect(got.distances[i][1]).toBe(0);
        for (let c = 2; c < n; c++) expect(Math.abs(got.distances[i][c] - 1)).toBeLessThan(1e-6);
      }
      // A non-degenerate row sees both at distance 1.
      const at = Array.from(got.indices[0]).indexOf(1);
      expect(Math.abs(got.distances[0][at] - 1)).toBeLessThan(1e-6);
    }
  );

  it('a zero query among non-zero training rows is at distance 1 from all of them', async () => {
    const dim = 3;
    const train = randomMatrix(20, dim, 1);
    const queries = Float32Array.from([0, 0, 0, 1, 2, 3]);
    const got = await knn(train, dim, 20, 'cosine', queries);
    const first = listRows(got, 20);
    expect(new Set(first.indices[0]).size).toBe(20);
    for (const d of first.distances[0]) expect(Math.abs(d - 1)).toBeLessThan(1e-6);
    // The other query is unaffected by the extra column.
    expectLists(
      { ...got, indices: got.indices.slice(20), distances: got.distances.slice(20), nRows: 1 },
      reference(train, dim, 20, 'cosine', queries.slice(3)),
      'cosine',
      train,
      dim,
      queries.slice(3)
    );
  });

  it('angularRows: unit rows, an extra column only when needed, padded to the alignment', () => {
    const dim = 3;
    const a = Float32Array.from([3, 0, 4, 1, 1, 1]);
    const plain = angularRows([{ data: a, n: 2 }], dim, false, 4);
    expect(plain.stride).toBe(4);
    expect(Array.from(plain.rows[0])).toEqual(
      Array.from(
        Float32Array.from([0.6, 0, 0.8, 0, 1 / Math.sqrt(3), 1 / Math.sqrt(3), 1 / Math.sqrt(3), 0])
      )
    );
    // Correlation: the constant row has zero norm and takes the extra column.
    const centred = angularRows([{ data: a, n: 2 }], dim, true, 4);
    expect(centred.stride).toBe(4);
    expect(Array.from(centred.rows[0].subarray(4))).toEqual([0, 0, 0, 1]);
    // An extra column at dim = 4 widens the rows to the next multiple.
    const wide = angularRows([{ data: new Float32Array(8), n: 2 }], 4, false, 4);
    expect(wide.stride).toBe(8);
    expect(Array.from(wide.rows[0].subarray(0, 8))).toEqual([0, 0, 0, 0, 1, 0, 0, 0]);
  });
});

describe('manhattan', () => {
  it('integer data: exact distances, ties by index', async () => {
    // On a grid, Manhattan distances are integers and tie often.
    const data = Float32Array.from([0, 0, 1, 0, 0, 1, 1, 1, 2, 0, 0, 2, -1, 0]);
    const got = listRows(await knn(data, 2, 7, 'manhattan'), 7);
    expect(Array.from(got.indices[0])).toEqual([0, 1, 2, 6, 3, 4, 5]);
    expect(Array.from(got.distances[0])).toEqual([0, 1, 1, 1, 2, 2, 2]);
  });

  it('differs from the Euclidean order where it should', async () => {
    // From the origin: (2, 0) is nearer than (1.2, 1.2) in L1 (2 vs 2.4), farther in L2 (2 vs 1.7).
    const data = Float32Array.from([0, 0, 2, 0, 1.2, 1.2]);
    const l1 = await knn(data, 2, 3, 'manhattan');
    const l2 = await knn(data, 2, 3, 'euclidean');
    expect(Array.from(l1.indices.subarray(0, 3))).toEqual([0, 1, 2]);
    expect(Array.from(l2.indices.subarray(0, 3))).toEqual([0, 2, 1]);
  });
});
