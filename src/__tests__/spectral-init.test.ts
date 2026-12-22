import { afterEach, describe, it, expect, vi } from 'vitest';
import { spectralInit, spectralLayout } from '../spectral-init';
import { computeFuzzySimplicialSet } from '../fuzzy-set';
import type { FuzzyGraph } from '../fuzzy-set';
import { makeRng } from '../rng';
import { exactKnn } from './test-helpers';

/**
 * Two unit-variance Gaussian blobs in 5-D whose centers are `offset` apart in
 * every coordinate. Points 0..half-1 are cluster A, the rest cluster B.
 */
function twoClusters(half: number, offset: number, seed = 0): number[][] {
  const rng = makeRng(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  return Array.from({ length: 2 * half }, (_, i) =>
    Array.from({ length: 5 }, () => gauss() + (i < half ? 0 : offset))
  );
}

function graphFor(points: number[][], k: number): FuzzyGraph {
  const { indices, distances } = exactKnn(points, k);
  return computeFuzzySimplicialSet(indices, distances, k);
}

describe('spectralInit', () => {
  const half = 25;
  const n = 2 * half;
  // Centers ~4.5 standard deviations apart: no overlap, but a handful of
  // cross-cluster k-NN edges keep the graph connected.
  const graph = graphFor(twoClusters(half, 2), 7);

  it('returns n * nComponents finite values', async () => {
    for (const nComponents of [1, 2, 3]) {
      const emb = await spectralInit(graph, n, nComponents, makeRng(1));
      expect(emb).toBeInstanceOf(Float32Array);
      expect(emb.length).toBe(n * nComponents);
      for (const v of emb) expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('rescales every dimension into [0, 10]', async () => {
    const nComponents = 2;
    const emb = await spectralInit(graph, n, nComponents, makeRng(2));
    for (let d = 0; d < nComponents; d++) {
      let mn = Infinity;
      let mx = -Infinity;
      for (let i = 0; i < n; i++) {
        const v = emb[i * nComponents + d];
        mn = Math.min(mn, v);
        mx = Math.max(mx, v);
      }
      expect(mn).toBeGreaterThanOrEqual(0);
      expect(mx).toBeLessThanOrEqual(10);
      // The full range is used, not a collapsed sliver.
      expect(mn).toBeCloseTo(0, 5);
      expect(mx).toBeCloseTo(10, 3);
    }
  });

  it('is deterministic for a seeded rng', async () => {
    const a = await spectralInit(graph, n, 2, makeRng(42));
    const b = await spectralInit(graph, n, 2, makeRng(42));
    expect(Array.from(a)).toEqual(Array.from(b));
  });

  it.each([1, 3])(
    'solves a cycle with full and partial filter blocks in %i dimensions',
    async (dim) => {
      // 6 or 7 trial vectors: one six-vector filter block, without and with a
      // vector left over. A cycle has known eigenvalues, each non-trivial low
      // frequency contributing a sine and cosine pair.
      const n = 240;
      const rows = Uint32Array.from({ length: n * 2 }, (_, e) => e >> 1);
      const cols = rows.map((i, e) => (i + n + (e % 2 ? 1 : -1)) % n);
      const vals = new Float32Array(rows.length).fill(1);
      const g = { rows, cols, vals, nVertices: n };
      const v = await spectralLayout(g, n, dim, makeRng(2), null);
      for (let d = 0; d < dim; d++) {
        const lambda = Math.cos((2 * Math.PI * (1 + Math.floor(d / 2))) / n);
        let residual = 0;
        let norm = 0;
        for (let i = 0; i < n; i++) {
          const x = v[i * dim + d];
          const y = (v[cols[2 * i] * dim + d] + v[cols[2 * i + 1] * dim + d]) / 2;
          residual += (y - lambda * x) ** 2;
          norm += x * x;
        }
        expect(norm).toBeCloseTo(1, 8);
        expect(Math.sqrt(residual)).toBeLessThan(2e-4);
      }
    }
  );

  it('depends on the seed only through the random start and jitter', async () => {
    const a = await spectralInit(graph, n, 2, makeRng(1));
    const b = await spectralInit(graph, n, 2, makeRng(2));
    expect(Array.from(a)).not.toEqual(Array.from(b));
  });

  it('separates two well-separated clusters along some axis', async () => {
    const nComponents = 2;
    for (let seed = 0; seed < 20; seed++) {
      const emb = await spectralInit(graph, n, nComponents, makeRng(seed));
      let separated = false;
      for (let d = 0; d < nComponents; d++) {
        const a: number[] = [];
        const b: number[] = [];
        for (let i = 0; i < n; i++) (i < half ? a : b).push(emb[i * nComponents + d]);
        if (Math.max(...a) < Math.min(...b) || Math.max(...b) < Math.min(...a)) {
          separated = true;
        }
      }
      expect(separated, `seed ${seed}`).toBe(true);
    }
  });

  it('separates clusters whose k-NN graphs are disconnected, for every seed', async () => {
    // Centers 10 apart in every coordinate: no cross-cluster k-NN edges.
    const points = twoClusters(half, 10);
    const disconnected = graphFor(points, 7);
    for (let e = 0; e < disconnected.rows.length; e++) {
      expect(disconnected.rows[e] < half).toBe(disconnected.cols[e] < half);
    }
    for (let seed = 0; seed < 20; seed++) {
      const emb = await spectralInit(disconnected, n, 2, makeRng(seed), points);
      for (const v of emb) expect(Number.isFinite(v)).toBe(true);
      // multi_component_layout: ±unit-vector meta-layout, each component
      // within half the distance to the other → separated along x.
      const ax: number[] = [];
      const bx: number[] = [];
      for (let i = 0; i < n; i++) (i < half ? ax : bx).push(emb[i * 2]);
      const separated = Math.max(...ax) < Math.min(...bx) || Math.max(...bx) < Math.min(...ax);
      expect(separated, `seed ${seed}`).toBe(true);
    }
  });

  it('gives far-apart small components distinct meta-layout positions', async () => {
    // 6 far-apart triples (k = 3): 6 components > 2 * nComponents, so the
    // component centroids get their own spectral layout (component_layout).
    // Their exp(-d²) affinities underflow to 0, a degenerate eigenproblem;
    // like ARPACK from a random start, the meta-layout is then a random basis,
    // not coordinate axes that would stack several components on one spot.
    const points: number[][] = [];
    for (let c = 0; c < 6; c++) {
      for (let p = 0; p < 3; p++) points.push([c * 50 + p * 0.1, (c % 2) * 30, p * 0.2]);
    }
    const g = graphFor(points, 3);
    for (let seed = 0; seed < 10; seed++) {
      const emb = await spectralInit(g, 18, 2, makeRng(seed), points);
      for (const v of emb) expect(Number.isFinite(v)).toBe(true);
      const centroids = Array.from({ length: 6 }, (_, c) => {
        let x = 0;
        let y = 0;
        for (let p = 0; p < 3; p++) {
          x += emb[(c * 3 + p) * 2] / 3;
          y += emb[(c * 3 + p) * 2 + 1] / 3;
        }
        return [x, y];
      });
      let minGap = Infinity;
      for (let a = 0; a < 6; a++) {
        for (let b = a + 1; b < 6; b++) {
          minGap = Math.min(
            minGap,
            Math.hypot(centroids[a][0] - centroids[b][0], centroids[a][1] - centroids[b][1])
          );
        }
      }
      // Layout is scaled to [0, 10]; stacked components would have gap ~0.
      expect(minGap, `seed ${seed}`).toBeGreaterThan(0.1);
    }
  });

  it('falls back to a random layout with fewer points than nComponents + 1', async () => {
    const tiny: FuzzyGraph = {
      rows: new Uint32Array([0, 1]),
      cols: new Uint32Array([1, 0]),
      vals: new Float32Array([1, 1]),
      nVertices: 2,
    };
    const a = await spectralInit(tiny, 2, 3, makeRng(1));
    const b = await spectralInit(tiny, 2, 3, makeRng(2));
    expect(Array.from(a)).not.toEqual(Array.from(b));
    for (const v of a) expect(Number.isFinite(v)).toBe(true);
  });

  it('returns finite output for a graph with no edges', async () => {
    const empty: FuzzyGraph = {
      rows: new Uint32Array(0),
      cols: new Uint32Array(0),
      vals: new Float32Array(0),
      nVertices: 6,
    };
    const emb = await spectralInit(empty, 6, 2, makeRng(5));
    expect(emb.length).toBe(6 * 2);
    for (const v of emb) expect(Number.isFinite(v)).toBe(true);
  });

  it('accepts flat inputs and interleaved components, including unsorted edge rows', async () => {
    const count = 6;
    const size = 5;
    const n = count * size;
    // Each component is a 5-cycle. Adjacent vertex ids belong to different
    // components, so a subgraph must translate both endpoints to local ids.
    const rows = Uint32Array.from({ length: 2 * n }, (_, e) => e >> 1);
    const cols = rows.map((r, e) => (r + n + (e % 2 ? count : -count)) % n);
    const vals = new Float32Array(rows.length).fill(1);
    const points = Array.from({ length: n }, (_, i) =>
      Float32Array.of(Math.sin(i), 0.1 * i, Math.cos(i))
    );
    const data = Float32Array.from(points.flatMap((row) => Array.from(row)));
    const graph = { rows, cols, vals, nVertices: n };
    const expected = await spectralInit(graph, n, 2, makeRng(8), points, 'cosine');
    const reversed = {
      rows: rows.slice().reverse(),
      cols: cols.slice().reverse(),
      vals,
      nVertices: n,
    };
    const actual = await spectralInit(reversed, n, 2, makeRng(8), { data, dim: 3 }, 'cosine');
    expect(actual).toEqual(expected);
    expect(actual.every(Number.isFinite)).toBe(true);
  });

  it('places thousands of isolated points deterministically without dense component affinities', async () => {
    const n = 8192;
    const graph = {
      rows: new Uint32Array(),
      cols: new Uint32Array(),
      vals: new Float32Array(),
      nVertices: n,
    };
    const flat = { data: new Float32Array(n), dim: 1 };
    const result = await spectralInit(graph, n, 2, makeRng(21), flat);
    expect(result.length).toBe(n * 2);
    expect(result.every((x) => Number.isFinite(x) && x >= 0 && x <= 10)).toBe(true);
    expect(result).toEqual(await spectralInit(graph, n, 2, makeRng(21), flat));
  });

  it('returns finite output for a two-point graph', async () => {
    const tiny: FuzzyGraph = {
      rows: new Uint32Array([0, 1]),
      cols: new Uint32Array([1, 0]),
      vals: new Float32Array([1, 1]),
      nVertices: 2,
    };
    const emb = await spectralInit(tiny, 2, 2, makeRng(6));
    expect(emb.length).toBe(2 * 2);
    for (const v of emb) expect(Number.isFinite(v)).toBe(true);
  });
});

/** Swiss roll: a 21 × ~70 sheet, so its lowest eigenvectors are cos(π j s) along the roll. */
function swissRoll(n: number, seed: number): number[][] {
  const rng = makeRng(seed);
  return Array.from({ length: n }, () => {
    const t = 1.5 * Math.PI * (1 + 2 * rng());
    return [t * Math.cos(t), 21 * rng(), t * Math.sin(t)];
  });
}

/** D^-1/2 W D^-1/2 as a dense row-major matrix. */
function normalizedAdjacency({ rows, cols, vals }: FuzzyGraph, n: number): Float64Array {
  const degree = new Float64Array(n);
  for (let e = 0; e < rows.length; e++) degree[rows[e]] += vals[e];
  const A = new Float64Array(n * n);
  for (let e = 0; e < rows.length; e++) {
    A[rows[e] * n + cols[e]] = vals[e] / Math.sqrt(degree[rows[e]] * degree[cols[e]]);
  }
  return A;
}

/** All eigenpairs of a dense symmetric matrix by cyclic Jacobi, largest first. */
function denseEigen(M: Float64Array, n: number): { value: number; vector: Float64Array }[] {
  const A = Array.from({ length: n }, (_, i) => M.slice(i * n, (i + 1) * n));
  const V = A.map((_, i) => Float64Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  // Rotates rows only: A ← JᵀA, then the same on the columns, V ← JᵀV.
  for (let sweep = 0; sweep < 30; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        off += apq * apq;
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * apq);
        const t = (theta < 0 ? -1 : 1) / (Math.abs(theta) + Math.hypot(theta, 1));
        const c = 1 / Math.hypot(t, 1);
        const s = t * c;
        for (const row of A) {
          const x = row[p];
          row[p] = c * x - s * row[q];
          row[q] = s * x + c * row[q];
        }
        for (const B of [A, V]) {
          const bp = B[p];
          const bq = B[q];
          for (let i = 0; i < n; i++) {
            const x = bp[i];
            bp[i] = c * x - s * bq[i];
            bq[i] = s * x + c * bq[i];
          }
        }
      }
    }
    if (off < 1e-28) break;
  }
  return V.map((vector, i) => ({ value: A[i][i], vector })).sort((a, b) => b.value - a.value);
}

/** Sine of the angle between column `d` of `layout` (unit) and the unit vector `v`. */
function sinError(layout: Float64Array, dim: number, d: number, v: Float64Array): number {
  let cos = 0;
  for (let i = 0; i < v.length; i++) cos += layout[i * dim + d] * v[i];
  let r = 0;
  for (let i = 0; i < v.length; i++) r += (layout[i * dim + d] - cos * v[i]) ** 2;
  return Math.sqrt(r);
}

describe('iterative eigensolver accuracy', () => {
  // From just above GRAPH_DENSE_MAX, where the iterative solver takes over.
  it.each([
    [21, 2],
    [51, 2],
    [100, 2],
    [100, 3],
    [150, 2],
    [199, 2],
    [200, 2],
  ])('matches a dense solver on small graphs (n = %i, %i dimensions)', async (n, dim) => {
    const rng = makeRng(n);
    const cloud = Array.from({ length: n }, () => Array.from({ length: 6 }, () => rng()));
    for (const points of [swissRoll(n, 3), cloud]) {
      const g = graphFor(points, 10);
      const pairs = denseEigen(normalizedAdjacency(g, n), n);
      expect(pairs[0].value).toBeCloseTo(1, 10);
      expect(pairs[1].value).toBeLessThan(1 - 1e-6); // connected
      const layout = await spectralLayout(g, n, dim, makeRng(1), null);
      for (let d = 0; d < dim; d++) {
        expect(sinError(layout, dim, d, pairs[d + 1].vector)).toBeLessThan(1e-5);
        // Deterministic sign: the entry of largest magnitude is positive.
        let best = 0;
        for (let i = 0; i < n; i++) {
          if (Math.abs(layout[i * dim + d]) > Math.abs(best)) best = layout[i * dim + d];
        }
        expect(best).toBeGreaterThan(0);
      }
    }
  });

  it.each(['complete', 'star'])('handles the degenerate spectrum of a %s graph', async (kind) => {
    const n = 80;
    const edges: [number, number][] = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i !== j && (kind === 'complete' || i === 0 || j === 0)) edges.push([i, j]);
      }
    }
    const g = {
      rows: Uint32Array.from(edges, (e) => e[0]),
      cols: Uint32Array.from(edges, (e) => e[1]),
      vals: new Float32Array(edges.length).fill(1),
      nVertices: n,
    };
    const A = normalizedAdjacency(g, n);
    const lambda = kind === 'complete' ? -1 / (n - 1) : 0;
    const v = await spectralLayout(g, n, 2, makeRng(4), null);
    for (let d = 0; d < 2; d++) {
      let residual = 0;
      let norm = 0;
      for (let i = 0; i < n; i++) {
        let y = 0;
        for (let j = 0; j < n; j++) y += A[i * n + j] * v[j * 2 + d];
        residual += (y - lambda * v[i * 2 + d]) ** 2;
        norm += v[i * 2 + d] ** 2;
      }
      expect(norm).toBeCloseTo(1, 8);
      expect(Math.sqrt(residual)).toBeLessThan(1e-7);
    }
  });

  it('resolves clustered eigenvalues on a long path', async () => {
    // Laplacian eigenvalues 1 - cos(π j / (n - 1)): 3.4e-6, 1.4e-5, 3.1e-5, ...
    // all below 1e-4, so an absolute residual bound of 1e-4 accepts mixtures.
    const n = 1200;
    const rows: number[] = [];
    const cols: number[] = [];
    for (let i = 0; i < n; i++) {
      for (const j of [i - 1, i + 1]) {
        if (j >= 0 && j < n) {
          rows.push(i);
          cols.push(j);
        }
      }
    }
    const g = {
      rows: Uint32Array.from(rows),
      cols: Uint32Array.from(cols),
      vals: new Float32Array(rows.length).fill(1),
      nVertices: n,
    };
    const v = await spectralLayout(g, n, 2, makeRng(1), null);
    for (let d = 0; d < 2; d++) {
      const exact = Float64Array.from({ length: n }, (_, i) => {
        const end = i === 0 || i === n - 1 ? Math.SQRT1_2 : 1;
        return (end * Math.cos((Math.PI * (d + 1) * i) / (n - 1))) / Math.sqrt((n - 1) / 2);
      });
      expect(sinError(v, 2, d, exact)).toBeLessThan(0.02);
    }
  });
});

describe('yielding', () => {
  afterEach(() => vi.restoreAllMocks());

  const n = 300;
  const points = swissRoll(n, 5);
  const connected = graphFor(points, 10);
  // Six far-apart copies of a 60-point roll: one solve per component.
  const roll = swissRoll(60, 6);
  const copies = Array.from({ length: 6 }, (_, c) =>
    roll.map(([x, y, z]) => [x + 1000 * c, y, z])
  ).flat();
  const split = graphFor(copies, 10);

  /** A clock on which every check finds the time slice used up, or none does. */
  const clock = (step: number) => {
    let now = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => (now += step));
  };

  it.each([
    ['connected', connected, points],
    ['disconnected', split, copies],
  ])('does not change the result (%s graph)', async (_, graph, data) => {
    const timers = vi.spyOn(globalThis, 'setTimeout');
    clock(0);
    const straight = await spectralInit(graph, data.length, 2, makeRng(3), data);
    expect(timers).not.toHaveBeenCalled();
    clock(1000);
    const yielding = await spectralInit(graph, data.length, 2, makeRng(3), data);
    expect(timers.mock.calls.length).toBeGreaterThan(5);
    expect(yielding).toEqual(straight);
  });

  it.each([
    ['connected', connected, points],
    ['disconnected', split, copies],
  ])('rejects with the abort reason (%s graph)', async (_, graph, data) => {
    clock(1000);
    const controller = new AbortController();
    const reason = new Error('stop');
    const result = spectralInit(
      graph,
      data.length,
      2,
      makeRng(3),
      data,
      'euclidean',
      controller.signal
    );
    controller.abort(reason);
    await expect(result).rejects.toBe(reason);
  });
});
