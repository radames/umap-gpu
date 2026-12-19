import { describe, it, expect, vi } from 'vitest';

// hnsw-knn depends on hnswlib-wasm (WASM) which isn't available in Node.
// Mock it so we can import the pure-math helpers from umap.ts.
vi.mock('../hnsw-knn', () => ({ computeKNN: vi.fn(), computeKNNWithIndex: vi.fn() }));

import { findAB, computeEpochsPerSample, pruneGraph } from '../umap';

// Reference values: umap-learn 0.6.1 `find_ab_params(spread, min_dist)`
// (scipy curve_fit). The full set is checked in umap-learn-parity.test.ts.
describe('findAB', () => {
  it('matches umap-learn for minDist=0.1, spread=1.0 (the default)', () => {
    const { a, b } = findAB(0.1, 1.0);
    expect(a).toBeCloseTo(1.5769434605754993, 10);
    expect(b).toBeCloseTo(0.8950608781680347, 10);
  });

  it('matches umap-learn for minDist=0.0, spread=1.0', () => {
    const { a, b } = findAB(0.0, 1.0);
    expect(a).toBeCloseTo(1.932808, 4);
    expect(b).toBeCloseTo(0.790495, 4);
  });

  it('matches umap-learn for minDist=0.5, spread=1.0', () => {
    const { a, b } = findAB(0.5, 1.0);
    expect(a).toBeCloseTo(0.583030, 4);
    expect(b).toBeCloseTo(1.334167, 4);
  });

  it('returns positive a and b for arbitrary parameters', () => {
    const { a, b } = findAB(0.25, 2.0);
    expect(a).toBeGreaterThan(0);
    expect(b).toBeGreaterThan(0);
  });
});

describe('pruneGraph', () => {
  const graph = {
    rows: new Uint32Array([0, 0, 1, 2]),
    cols: new Uint32Array([1, 2, 0, 0]),
    vals: new Float32Array([1.0, 0.004, 1.0, 0.006]),
    nVertices: 3,
  };

  it('drops edges with weight below max / nEpochs and keeps order', () => {
    const p = pruneGraph(graph, 200); // threshold 0.005
    expect(Array.from(p.rows)).toEqual([0, 1, 2]);
    expect(Array.from(p.cols)).toEqual([1, 0, 0]);
    expect(Array.from(p.vals)).toEqual([1.0, 1.0, Math.fround(0.006)]);
    expect(p.nVertices).toBe(3);
  });

  it('keeps everything when no edge is below the threshold', () => {
    expect(pruneGraph(graph, 1000).rows.length).toBe(4);
  });
});

describe('computeEpochsPerSample', () => {
  it('assigns period 1 to the max-weight edge', () => {
    const weights = new Float32Array([0.5, 1.0, 0.25]);
    const result = computeEpochsPerSample(weights, 100);
    // max weight → sampled every epoch
    expect(result[1]).toBeCloseTo(1);
  });

  it('assigns proportional periods to lower-weight edges', () => {
    const weights = new Float32Array([0.5, 1.0]);
    const result = computeEpochsPerSample(weights, 200);
    // umap-learn: nEpochs / (nEpochs * w / max) — half the weight, twice the period
    expect(result[0]).toBe(2);
    expect(result[1]).toBe(1);
  });

  it('assigns -1 to zero-weight edges', () => {
    const weights = new Float32Array([0.0, 1.0]);
    const result = computeEpochsPerSample(weights, 100);
    expect(result[0]).toBe(-1);
  });
});
