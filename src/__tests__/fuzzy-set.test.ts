import { describe, it, expect } from 'vitest';
import {
  computeFuzzySimplicialSet,
  computeTransformFuzzyWeights,
  smoothKnnDist,
} from '../fuzzy-set';

// k-NN rows follow umap-learn's convention: the point itself first (distance
// 0), then its nearest other points. Exact values against umap-learn are
// checked in umap-learn-parity.test.ts.

describe('computeFuzzySimplicialSet', () => {
  // Minimal 3-point dataset: self + 2 neighbors each (k = 3)
  const indices = [
    [0, 1, 2],
    [1, 0, 2],
    [2, 1, 0],
  ];
  const distances = [
    [0, 0.5, 1.0],
    [0, 0.5, 0.8],
    [0, 0.8, 1.0],
  ];

  it('returns the correct number of vertices', () => {
    const graph = computeFuzzySimplicialSet(indices, distances, 3);
    expect(graph.nVertices).toBe(3);
  });

  it('produces a non-empty edge list', () => {
    const graph = computeFuzzySimplicialSet(indices, distances, 3);
    expect(graph.rows.length).toBeGreaterThan(0);
    expect(graph.cols.length).toBe(graph.rows.length);
    expect(graph.vals.length).toBe(graph.rows.length);
  });

  it('all edge weights are in (0, 1] and there are no self-loops', () => {
    const graph = computeFuzzySimplicialSet(indices, distances, 3);
    for (let e = 0; e < graph.rows.length; e++) {
      expect(graph.vals[e]).toBeGreaterThan(0);
      expect(graph.vals[e]).toBeLessThanOrEqual(1);
      expect(graph.rows[e]).not.toBe(graph.cols[e]);
    }
  });

  it('edges are sorted by row, then column', () => {
    const graph = computeFuzzySimplicialSet(indices, distances, 3);
    for (let e = 1; e < graph.rows.length; e++) {
      const prev = graph.rows[e - 1] * 3 + graph.cols[e - 1];
      expect(graph.rows[e] * 3 + graph.cols[e]).toBeGreaterThan(prev);
    }
  });

  it('graph is symmetric with equal weights in both directions', () => {
    const graph = computeFuzzySimplicialSet(indices, distances, 3);
    const w = new Map<string, number>();
    for (let e = 0; e < graph.rows.length; e++) {
      w.set(`${graph.rows[e]},${graph.cols[e]}`, graph.vals[e]);
    }
    for (const [key, v] of w) {
      const [r, c] = key.split(',');
      expect(w.get(`${c},${r}`)).toBe(v);
    }
  });

  it('nearest neighbor (distance == rho) gets membership 1, so its union weight is 1', () => {
    const idx2 = [
      [0, 1],
      [1, 0],
    ];
    const dist2 = [
      [0, 0.1],
      [0, 0.1],
    ];
    const graph = computeFuzzySimplicialSet(idx2, dist2, 2);
    expect(graph.rows.length).toBe(2);
    for (const v of graph.vals) expect(v).toBe(1);
  });

  it('union P + Q - PQ, intersection PQ, and mixtures in between', () => {
    // 0 and 1 are mutual nearest neighbors; 2 has 1 as its 2nd neighbor but
    // is nobody else's neighbor, so the 2→1 edge is one-directional.
    const idx = [
      [0, 1, 2],
      [1, 0, 2],
      [2, 0, 1],
    ];
    const dist = [
      [0, 1, 3],
      [0, 1, 2],
      [0, 3, 3.5],
    ];
    const { sigmas, rhos } = smoothKnnDist(dist, 3);
    const directed = (i: number, j: number) => {
      const c = idx[i].indexOf(j);
      if (c < 0) return 0;
      const d = dist[i][c] - rhos[i];
      return d <= 0 ? 1 : Math.exp(-d / sigmas[i]);
    };
    const weight = (g: ReturnType<typeof computeFuzzySimplicialSet>, i: number, j: number) => {
      for (let e = 0; e < g.rows.length; e++)
        if (g.rows[e] === i && g.cols[e] === j) return g.vals[e];
      return 0;
    };
    const p = directed(1, 2);
    const q = directed(2, 1);
    const union = computeFuzzySimplicialSet(idx, dist, 3, 1.0);
    const inter = computeFuzzySimplicialSet(idx, dist, 3, 0.0);
    const mixed = computeFuzzySimplicialSet(idx, dist, 3, 0.25);
    expect(weight(union, 1, 2)).toBeCloseTo(p + q - p * q, 6);
    expect(weight(inter, 1, 2)).toBeCloseTo(p * q, 6);
    expect(weight(mixed, 1, 2)).toBeCloseTo(0.25 * (p + q - p * q) + 0.75 * p * q, 6);
  });

  it('higher localConnectivity raises weights (more neighbors fully connected)', () => {
    const lc1 = computeFuzzySimplicialSet(indices, distances, 3, 1.0, 1.0);
    const lc2 = computeFuzzySimplicialSet(indices, distances, 3, 1.0, 2.0);
    expect(lc2.rows.length).toBe(lc1.rows.length);
    for (let e = 0; e < lc1.vals.length; e++) {
      expect(lc2.vals[e]).toBeGreaterThanOrEqual(lc1.vals[e]);
    }
    // With 2 fully connected neighbors out of 2, every weight is 1.
    for (const v of lc2.vals) expect(v).toBe(1);
  });
});

describe('smoothKnnDist', () => {
  it('rho is the nearest nonzero distance; sigma solves the log2(k) target', () => {
    const dist = [[0, 1, 2, 4]];
    const { sigmas, rhos } = smoothKnnDist(dist, 4);
    expect(rhos[0]).toBe(1);
    let psum = 0;
    for (let j = 1; j < 4; j++) psum += Math.exp(-Math.max(0, dist[0][j] - 1) / sigmas[0]);
    expect(psum).toBeCloseTo(Math.log2(4), 4);
  });

  it('fractional localConnectivity interpolates rho between neighbors', () => {
    const { rhos } = smoothKnnDist([[0, 1, 2, 4]], 4, 1.5);
    expect(rhos[0]).toBeCloseTo(1.5, 6);
  });
});

describe('computeTransformFuzzyWeights', () => {
  it('uses localConnectivity - 1 (rho = 0 by default), so no weight is exactly 1', () => {
    // New point's 3 nearest training points.
    const g = computeTransformFuzzyWeights([[4, 2, 7]], [[0.5, 1, 2]], 3);
    expect(Array.from(g.rows)).toEqual([0, 0, 0]);
    expect(Array.from(g.cols)).toEqual([4, 2, 7]); // k-NN order kept
    for (const v of g.vals) {
      expect(v).toBeGreaterThan(0);
      expect(v).toBeLessThan(1);
    }
    expect(g.vals[0]).toBeGreaterThan(g.vals[1]);
    expect(g.vals[1]).toBeGreaterThan(g.vals[2]);
  });

  it('keeps a training neighbor whose index equals the query row (bipartite)', () => {
    const g = computeTransformFuzzyWeights([[0, 1]], [[0, 1]], 2);
    expect(Array.from(g.cols)).toContain(0);
  });
});
