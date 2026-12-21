import { describe, it, expect } from 'vitest';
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

  it('returns n * nComponents finite values', () => {
    for (const nComponents of [1, 2, 3]) {
      const emb = spectralInit(graph, n, nComponents, makeRng(1));
      expect(emb).toBeInstanceOf(Float32Array);
      expect(emb.length).toBe(n * nComponents);
      for (const v of emb) expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('rescales every dimension into [0, 10]', () => {
    const nComponents = 2;
    const emb = spectralInit(graph, n, nComponents, makeRng(2));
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

  it('is deterministic for a seeded rng', () => {
    const a = spectralInit(graph, n, 2, makeRng(42));
    const b = spectralInit(graph, n, 2, makeRng(42));
    expect(Array.from(a)).toEqual(Array.from(b));
  });

  it.each([1, 3])('solves a cycle with a partial final block in %i dimensions', (dim) => {
    // 5 or 7 trial vectors exercise both sizes of partial blocks after the
    // three-vector sparse products. A cycle has known eigenvalues, each
    // non-trivial low frequency contributing a sine and cosine pair.
    const n = 240;
    const rows = Uint32Array.from({ length: n * 2 }, (_, e) => e >> 1);
    const cols = rows.map((i, e) => (i + n + (e % 2 ? 1 : -1)) % n);
    const vals = new Float32Array(rows.length).fill(1);
    const g = { rows, cols, vals, nVertices: n };
    const v = spectralLayout(g, n, dim, makeRng(2), null);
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
  });

  it('depends on the seed only through the random start and jitter', () => {
    const a = spectralInit(graph, n, 2, makeRng(1));
    const b = spectralInit(graph, n, 2, makeRng(2));
    expect(Array.from(a)).not.toEqual(Array.from(b));
  });

  it('separates two well-separated clusters along some axis', () => {
    const nComponents = 2;
    for (let seed = 0; seed < 20; seed++) {
      const emb = spectralInit(graph, n, nComponents, makeRng(seed));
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

  it('separates clusters whose k-NN graphs are disconnected, for every seed', () => {
    // Centers 10 apart in every coordinate: no cross-cluster k-NN edges.
    const points = twoClusters(half, 10);
    const disconnected = graphFor(points, 7);
    for (let e = 0; e < disconnected.rows.length; e++) {
      expect(disconnected.rows[e] < half).toBe(disconnected.cols[e] < half);
    }
    for (let seed = 0; seed < 20; seed++) {
      const emb = spectralInit(disconnected, n, 2, makeRng(seed), points);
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

  it('gives far-apart small components distinct meta-layout positions', () => {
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
      const emb = spectralInit(g, 18, 2, makeRng(seed), points);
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

  it('falls back to a random layout with fewer points than nComponents + 1', () => {
    const tiny: FuzzyGraph = {
      rows: new Uint32Array([0, 1]),
      cols: new Uint32Array([1, 0]),
      vals: new Float32Array([1, 1]),
      nVertices: 2,
    };
    const a = spectralInit(tiny, 2, 3, makeRng(1));
    const b = spectralInit(tiny, 2, 3, makeRng(2));
    expect(Array.from(a)).not.toEqual(Array.from(b));
    for (const v of a) expect(Number.isFinite(v)).toBe(true);
  });

  it('returns finite output for a graph with no edges', () => {
    const empty: FuzzyGraph = {
      rows: new Uint32Array(0),
      cols: new Uint32Array(0),
      vals: new Float32Array(0),
      nVertices: 6,
    };
    const emb = spectralInit(empty, 6, 2, makeRng(5));
    expect(emb.length).toBe(6 * 2);
    for (const v of emb) expect(Number.isFinite(v)).toBe(true);
  });

  it('accepts flat inputs and interleaved components, including unsorted edge rows', () => {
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
    const expected = spectralInit(graph, n, 2, makeRng(8), points, 'cosine');
    const reversed = {
      rows: rows.slice().reverse(),
      cols: cols.slice().reverse(),
      vals,
      nVertices: n,
    };
    const actual = spectralInit(reversed, n, 2, makeRng(8), { data, dim: 3 }, 'cosine');
    expect(actual).toEqual(expected);
    expect(actual.every(Number.isFinite)).toBe(true);
  });

  it('places thousands of isolated points deterministically without dense component affinities', () => {
    const n = 8192;
    const graph = {
      rows: new Uint32Array(),
      cols: new Uint32Array(),
      vals: new Float32Array(),
      nVertices: n,
    };
    const flat = { data: new Float32Array(n), dim: 1 };
    const result = spectralInit(graph, n, 2, makeRng(21), flat);
    expect(result.length).toBe(n * 2);
    expect(result.every((x) => Number.isFinite(x) && x >= 0 && x <= 10)).toBe(true);
    expect(result).toEqual(spectralInit(graph, n, 2, makeRng(21), flat));
  });

  it('returns finite output for a two-point graph', () => {
    const tiny: FuzzyGraph = {
      rows: new Uint32Array([0, 1]),
      cols: new Uint32Array([1, 0]),
      vals: new Float32Array([1, 1]),
      nVertices: 2,
    };
    const emb = spectralInit(tiny, 2, 2, makeRng(6));
    expect(emb.length).toBe(2 * 2);
    for (const v of emb) expect(Number.isFinite(v)).toBe(true);
  });
});
