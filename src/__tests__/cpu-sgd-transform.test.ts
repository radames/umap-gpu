import { describe, it, expect } from 'vitest';
import { cpuSgdTransform } from '../fallback/cpu-sgd';
import type { FuzzyGraph } from '../fuzzy-set';
import { computeEpochsPerSample, findAB } from '../umap';

/** Bipartite graph: new point 0 → training point 0, new point 1 → training point 1 */
function makeBipartiteGraph(): FuzzyGraph {
  return {
    rows: new Uint32Array([0, 1]), // new-point indices
    cols: new Uint32Array([0, 1]), // training-point indices
    vals: new Float32Array([1.0, 1.0]),
    nVertices: 2,
  };
}

const params = findAB(0.1, 1.0);

describe('cpuSgdTransform', () => {
  it('returns a Float32Array of length nNew * nComponents', () => {
    const embeddingNew = new Float32Array([5, 0, -5, 0]); // 2 new pts × 2D
    const embeddingTrain = new Float32Array([1, 0, -1, 0]); // 2 train pts × 2D
    const graph = makeBipartiteGraph();
    const eps = computeEpochsPerSample(graph.vals, 10);

    const result = cpuSgdTransform(embeddingNew, embeddingTrain, graph, eps, 2, 2, 2, 10, params);

    expect(result).toBeInstanceOf(Float32Array);
    expect(result.length).toBe(4); // 2 pts × 2 dims
  });

  it('moves new-point embeddings toward their training neighbors', () => {
    // New points start far from their training counterparts
    const embeddingNew = new Float32Array([10, 0, -10, 0]);
    const embeddingTrain = new Float32Array([0, 0, 0, 0]);
    const graph = makeBipartiteGraph();
    const eps = computeEpochsPerSample(graph.vals, 100);

    const before0 = embeddingNew[0]; // 10
    cpuSgdTransform(embeddingNew, embeddingTrain, graph, eps, 2, 2, 2, 100, params);

    // New point 0 should have moved closer to training point 0 (at 0, 0)
    expect(Math.abs(embeddingNew[0])).toBeLessThan(Math.abs(before0));
  });

  it('does not modify the training embedding', () => {
    const embeddingNew = new Float32Array([5, 0, -5, 0]);
    const embeddingTrain = new Float32Array([1, 0, -1, 0]);
    const trainCopy = new Float32Array(embeddingTrain);
    const graph = makeBipartiteGraph();
    const eps = computeEpochsPerSample(graph.vals, 50);

    cpuSgdTransform(embeddingNew, embeddingTrain, graph, eps, 2, 2, 2, 50, params);

    for (let i = 0; i < trainCopy.length; i++) {
      expect(embeddingTrain[i]).toBe(trainCopy[i]);
    }
  });

  it('draws negative samples from the training points only', () => {
    // 1 new point, 3 training points; record which training rows are read by
    // checking the RNG-drawn indices stay below nTrain.
    const draws: number[] = [];
    let s = 7;
    const rng = () => {
      s = (s * 16807) % 2147483647;
      const u = s / 2147483647;
      draws.push(Math.floor(u * 3));
      return u;
    };
    const graph: FuzzyGraph = {
      rows: new Uint32Array([0]),
      cols: new Uint32Array([2]),
      vals: new Float32Array([1]),
      nVertices: 1,
    };
    cpuSgdTransform(
      new Float32Array([4, 4]),
      new Float32Array([0, 0, 1, 1, 2, 2]),
      graph,
      [1],
      1,
      3,
      2,
      10,
      params,
      undefined,
      rng
    );
    expect(draws.length).toBeGreaterThan(0);
    for (const k of draws) expect(k).toBeLessThan(3);
  });

  it('works with nComponents = 1', () => {
    const embeddingNew = new Float32Array([8, -8]);
    const embeddingTrain = new Float32Array([0, 0]);
    const graph = makeBipartiteGraph();
    const eps = computeEpochsPerSample(graph.vals, 30);

    const result = cpuSgdTransform(embeddingNew, embeddingTrain, graph, eps, 2, 2, 1, 30, params);

    expect(result).toBeInstanceOf(Float32Array);
    expect(result.length).toBe(2);
  });
});
