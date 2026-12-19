import { describe, it, expect, vi, beforeEach } from 'vitest';

// Mock the HNSW wrapper (WASM is unavailable in Node) with an exact
// brute-force k-NN (self included at column 0, like the real wrapper) so
// results depend on the actual input values. The fake
// index records dispose() calls and refuses to search once disposed, like the
// real one.
vi.mock('../hnsw-knn', () => {
  type Rows = ArrayLike<number>[];

  const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => {
    let s = 0;
    for (let d = 0; d < a.length; d++) s += (a[d] - b[d]) ** 2;
    return Math.sqrt(s);
  };

  const search = (train: Rows, query: ArrayLike<number>, k: number) => {
    const order = train
      .map((row, j) => ({ j, d: dist(query, row) }))
      .sort((a, b) => a.d - b.d || a.j - b.j)
      .slice(0, k);
    return { idx: order.map((o) => o.j), dst: order.map((o) => o.d) };
  };

  const computeKNNWithIndex = vi.fn(async (vectors: Rows, k: number) => {
    const train = vectors.map((v) => Array.from(v));
    const indices: number[][] = [];
    const distances: number[][] = [];
    train.forEach((row, i) => {
      const { idx, dst } = search(train, row, k);
      indices.push(idx);
      distances.push(dst);
    });
    let disposed = false;
    const index = {
      searchKnn: vi.fn((queries: Rows, kq: number) => {
        if (disposed) throw new Error('HNSW index has been disposed');
        const out = queries.map((q) => search(train, q, kq));
        return { indices: out.map((o) => o.idx), distances: out.map((o) => o.dst) };
      }),
      dispose: vi.fn(() => {
        disposed = true;
      }),
    };
    return { knn: { indices, distances }, index };
  });

  return { computeKNNWithIndex };
});

import { UMAP, fit } from '../umap';
import { computeKNNWithIndex } from '../hnsw-knn';
import { normalizeInput } from '../input';

const knnMock = vi.mocked(computeKNNWithIndex);

/** Index object returned by the n-th computeKNNWithIndex call. */
async function indexOfCall(n: number) {
  const { index } = await knnMock.mock.results[n].value;
  return index as unknown as {
    searchKnn: ReturnType<typeof vi.fn>;
    dispose: ReturnType<typeof vi.fn>;
  };
}

/** Two loose clusters; values rounded to float32 so every input form is identical. */
function makeVectors(n: number, dim: number, offset = 0): number[][] {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: dim }, (_, d) =>
      Math.fround(Math.sin((i + offset) * 0.7 + d) + (i % 2) * 5)
    )
  );
}

function flatten(rows: number[][]): { data: Float32Array; dim: number } {
  const dim = rows[0].length;
  const data = new Float32Array(rows.length * dim);
  rows.forEach((r, i) => data.set(r, i * dim));
  return { data, dim };
}

function expectFinite(arr: Float32Array) {
  for (const v of arr) expect(Number.isFinite(v)).toBe(true);
}

describe('input validation', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  describe('normalizeInput()', () => {
    it('returns rows, n and dim for number[][]', () => {
      const rows = makeVectors(4, 3);
      const out = normalizeInput(rows, 'test');
      expect(out.n).toBe(4);
      expect(out.dim).toBe(3);
      expect(out.rows).toBe(rows);
    });

    it('splits flat data into zero-copy row views', () => {
      const flat = flatten(makeVectors(5, 3));
      const out = normalizeInput(flat, 'test');
      expect(out.n).toBe(5);
      expect(out.dim).toBe(3);
      const row = out.rows[2] as Float32Array;
      expect(row).toBeInstanceOf(Float32Array);
      expect(row.buffer).toBe(flat.data.buffer);
      expect(Array.from(row)).toEqual(Array.from(flat.data.subarray(6, 9)));
    });

    it('rejects input that is not a supported shape', () => {
      expect(() => normalizeInput({} as never, 'test')).toThrow(/expected number\[\]\[\]/);
      expect(() => normalizeInput([1, 2, 3] as never, 'test')).toThrow(
        /number\[\] or Float32Array/
      );
      expect(() => normalizeInput(null as never, 'test')).toThrow(/expected number\[\]\[\]/);
    });

    it('rejects flat data with a bad dim or length', () => {
      const data = new Float32Array(6);
      expect(() => normalizeInput({ data, dim: 0 }, 'test')).toThrow(
        /dim must be a positive integer/
      );
      expect(() => normalizeInput({ data, dim: 1.5 }, 'test')).toThrow(
        /dim must be a positive integer/
      );
      expect(() => normalizeInput({ data, dim: 4 }, 'test')).toThrow(/not a multiple of dim 4/);
    });

    it('rejects zero-dimensional points', () => {
      expect(() => normalizeInput([[], []], 'test')).toThrow(/at least one dimension/);
    });
  });

  describe('fit()', () => {
    it('rejects empty input', async () => {
      await expect(new UMAP().fit([])).rejects.toThrow('UMAP.fit(): input is empty');
      await expect(new UMAP().fit({ data: new Float32Array(0), dim: 3 })).rejects.toThrow(
        'UMAP.fit(): input is empty'
      );
      expect(knnMock).not.toHaveBeenCalled();
    });

    it('rejects ragged rows', async () => {
      const rows = makeVectors(5, 4);
      rows[2] = rows[2].slice(0, 3);
      await expect(new UMAP({ nNeighbors: 3 }).fit(rows)).rejects.toThrow(
        'point 2 has 3 dimensions, expected 4'
      );
    });

    it('rejects NaN and Infinity', async () => {
      const withNaN = makeVectors(5, 4);
      withNaN[3][1] = NaN;
      await expect(new UMAP({ nNeighbors: 3 }).fit(withNaN)).rejects.toThrow(
        'point 3 has a non-finite value at dimension 1'
      );

      const withInf = makeVectors(5, 4).map((r) => new Float32Array(r));
      withInf[0][0] = Infinity;
      await expect(new UMAP({ nNeighbors: 3 }).fit(withInf)).rejects.toThrow(
        'point 0 has a non-finite value at dimension 0'
      );

      const flat = flatten(makeVectors(5, 4));
      flat.data[9] = -Infinity; // point 2, dimension 1
      await expect(new UMAP({ nNeighbors: 3 }).fit(flat)).rejects.toThrow(
        'point 2 has a non-finite value at dimension 1'
      );
      expect(knnMock).not.toHaveBeenCalled();
    });

    it('requires at least 2 points', async () => {
      await expect(new UMAP().fit([[1, 2, 3]])).rejects.toThrow(
        'UMAP.fit(): at least 2 points are required'
      );
    });

    it('clamps nNeighbors to n - 1 when n <= nNeighbors', async () => {
      const umap = new UMAP({ nNeighbors: 15, nEpochs: 10, seed: 1 });
      await umap.fit(makeVectors(6, 4));
      expect(knnMock).toHaveBeenCalledWith(expect.anything(), 5, expect.anything());
      expect(umap.embedding!.length).toBe(6 * 2);
      expectFinite(umap.embedding!);

      // transform() reuses the clamped neighbor count.
      const out = await umap.transform(makeVectors(3, 4, 100));
      const index = await indexOfCall(0);
      expect(index.searchKnn).toHaveBeenCalledWith(expect.anything(), 5);
      expect(out.length).toBe(3 * 2);
      expectFinite(out);
    });

    it('works with exactly 2 points', async () => {
      const embedding = await fit(makeVectors(2, 3), { nEpochs: 10, seed: 3 });
      expect(embedding.length).toBe(2 * 2);
      expectFinite(embedding);
    });
  });

  describe('transform()', () => {
    it('rejects points of a different dimensionality than the training data', async () => {
      const umap = new UMAP({ nNeighbors: 3, nEpochs: 5 });
      await umap.fit(makeVectors(10, 4));
      await expect(umap.transform(makeVectors(2, 5))).rejects.toThrow(
        'UMAP.transform(): points have 5 dimensions but the model was fitted on 4'
      );
      await expect(umap.transform(flatten(makeVectors(2, 3)))).rejects.toThrow(/fitted on 4/);
    });

    it('rejects empty and non-finite input', async () => {
      const umap = new UMAP({ nNeighbors: 3, nEpochs: 5 });
      await umap.fit(makeVectors(10, 4));
      await expect(umap.transform([])).rejects.toThrow('UMAP.transform(): input is empty');
      const bad = makeVectors(2, 4);
      bad[1][2] = NaN;
      await expect(umap.transform(bad)).rejects.toThrow('point 1 has a non-finite value');
    });
  });

  describe('constructor options', () => {
    it.each([
      [{ nComponents: 0 }, /nComponents must be a positive integer/],
      [{ nComponents: 1.5 }, /nComponents must be a positive integer/],
      [{ nNeighbors: 1 }, /nNeighbors must be an integer >= 2/],
      [{ nNeighbors: 2.5 }, /nNeighbors must be an integer >= 2/],
      [{ nNeighbors: NaN }, /nNeighbors must be an integer >= 2/],
      [{ nEpochs: -1 }, /nEpochs must be a non-negative integer/],
      [{ nEpochs: 10.5 }, /nEpochs must be a non-negative integer/],
      [{ spread: 0 }, /spread must be a positive number/],
      [{ spread: Infinity }, /spread must be a positive number/],
      [{ minDist: -0.1 }, /minDist must be in \[0, spread\]/],
      [{ minDist: 2, spread: 1 }, /minDist must be in \[0, spread\]/],
      [{ minDist: NaN }, /minDist must be in \[0, spread\]/],
      [{ learningRate: -1 }, /learningRate must be a non-negative number/],
      [{ learningRate: NaN }, /learningRate must be a non-negative number/],
      [{ repulsionStrength: -0.5 }, /repulsionStrength must be a non-negative number/],
      [{ repulsionStrength: Infinity }, /repulsionStrength must be a non-negative number/],
      [{ negativeSampleRate: -1 }, /negativeSampleRate must be a non-negative number/],
      [{ localConnectivity: -1 }, /localConnectivity must be a non-negative number/],
      [{ setOpMixRatio: -0.1 }, /setOpMixRatio must be in \[0, 1\]/],
      [{ setOpMixRatio: 1.5 }, /setOpMixRatio must be in \[0, 1\]/],
      [{ setOpMixRatio: NaN }, /setOpMixRatio must be in \[0, 1\]/],
    ])('rejects %o', (opts, message) => {
      expect(() => new UMAP(opts)).toThrow(message);
    });

    it('accepts boundary values', () => {
      expect(() => new UMAP({ nNeighbors: 2, nEpochs: 0, minDist: 0 })).not.toThrow();
      expect(() => new UMAP({ minDist: 1, spread: 1 })).not.toThrow();
      expect(
        () =>
          new UMAP({
            learningRate: 0,
            repulsionStrength: 0,
            negativeSampleRate: 0,
            localConnectivity: 0,
            setOpMixRatio: 0,
          })
      ).not.toThrow();
      expect(() => new UMAP({ setOpMixRatio: 1, negativeSampleRate: 2.5 })).not.toThrow();
    });

    it.each([
      { learningRate: 0.5 },
      { repulsionStrength: 0.2 },
      { negativeSampleRate: 1 },
      { localConnectivity: 2 },
      { setOpMixRatio: 0.3 },
    ])('%o is used by fit()', async (opt) => {
      const rows = makeVectors(16, 4);
      const base = { nNeighbors: 5, nEpochs: 30, seed: 11 };
      const ref = await fit(rows, base);
      const changed = await fit(rows, { ...base, ...opt });
      expectFinite(changed);
      expect(Array.from(changed)).not.toEqual(Array.from(ref));
    });

    it('learningRate 0 leaves the initial layout unchanged', async () => {
      const rows = makeVectors(16, 4);
      const init = await fit(rows, { nNeighbors: 5, nEpochs: 0, seed: 5 });
      const frozen = await fit(rows, { nNeighbors: 5, nEpochs: 30, seed: 5, learningRate: 0 });
      expect(Array.from(frozen)).toEqual(Array.from(init));
    });

    it('fit() validates options too', async () => {
      await expect(fit(makeVectors(5, 3), { nComponents: 0 })).rejects.toThrow(/nComponents/);
    });
  });

  describe('input forms', () => {
    it('number[][], Float32Array[] and flat { data, dim } give the same result', async () => {
      const rows = makeVectors(12, 4);
      const typed = rows.map((r) => new Float32Array(r));
      const flat = flatten(rows);
      const opts = { nNeighbors: 4, nEpochs: 20, seed: 42 };

      const fromRows = await fit(rows, opts);
      const fromTyped = await fit(typed, opts);
      const fromFlat = await fit(flat, opts);

      expect(Array.from(fromTyped)).toEqual(Array.from(fromRows));
      expect(Array.from(fromFlat)).toEqual(Array.from(fromRows));
    });

    it('transform() accepts every input form', async () => {
      const queries = makeVectors(3, 4, 50);
      const results: number[][] = [];
      for (const q of [queries, queries.map((r) => new Float32Array(r)), flatten(queries)]) {
        const umap = new UMAP({ nNeighbors: 4, nEpochs: 20, seed: 7 });
        await umap.fit(makeVectors(12, 4));
        results.push(Array.from(await umap.transform(q)));
      }
      expect(results[1]).toEqual(results[0]);
      expect(results[2]).toEqual(results[0]);
    });
  });

  describe('dispose()', () => {
    it('releases the index; transform() then throws', async () => {
      const umap = new UMAP({ nNeighbors: 3, nEpochs: 5 });
      await umap.fit(makeVectors(10, 4));
      const index = await indexOfCall(0);

      umap.dispose();
      expect(index.dispose).toHaveBeenCalledTimes(1);
      expect(umap.embedding).not.toBeNull(); // embedding is kept
      await expect(umap.transform(makeVectors(2, 4))).rejects.toThrow(/disposed/);

      umap.dispose(); // second call is a no-op
      expect(index.dispose).toHaveBeenCalledTimes(1);
    });

    it('fit() after dispose() makes transform() usable again', async () => {
      const umap = new UMAP({ nNeighbors: 3, nEpochs: 5 });
      await umap.fit(makeVectors(10, 4));
      umap.dispose();
      await umap.fit(makeVectors(10, 4));
      await expect(umap.transform(makeVectors(2, 4))).resolves.toBeInstanceOf(Float32Array);
    });

    it('refitting disposes the previous index', async () => {
      const umap = new UMAP({ nNeighbors: 3, nEpochs: 5 });
      await umap.fit(makeVectors(10, 4));
      await umap.fit(makeVectors(8, 3));
      const first = await indexOfCall(0);
      const second = await indexOfCall(1);
      expect(first.dispose).toHaveBeenCalledTimes(1);
      expect(second.dispose).not.toHaveBeenCalled();
      // The model now expects the new dimensionality.
      await expect(umap.transform(makeVectors(2, 3))).resolves.toHaveLength(2 * 2);
      await expect(umap.transform(makeVectors(2, 4))).rejects.toThrow(/fitted on 3/);
    });

    it('a failed refit keeps the previous model and frees the new index', async () => {
      const umap = new UMAP({ nNeighbors: 3, nEpochs: 5 });
      await umap.fit(makeVectors(10, 4));
      const before = umap.embedding;

      // Make the layout stage (pruning + init + SGD start) fail on the next fit().
      vi.spyOn(
        umap as unknown as { _startLayout: () => Promise<unknown> },
        '_startLayout'
      ).mockRejectedValueOnce(new Error('boom'));
      await expect(umap.fit(makeVectors(6, 3))).rejects.toThrow('boom');

      const first = await indexOfCall(0);
      const failed = await indexOfCall(1);
      expect(failed.dispose).toHaveBeenCalledTimes(1);
      expect(first.dispose).not.toHaveBeenCalled();
      expect(umap.embedding).toBe(before);
      await expect(umap.transform(makeVectors(2, 4))).resolves.toHaveLength(2 * 2);
    });
  });
});
