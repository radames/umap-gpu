import { describe, it, expect } from 'vitest';
import { alphaSchedule, cpuSgd } from '../fallback/cpu-sgd';
import { computeEpochsPerSample, findAB } from '../umap';
import type { FuzzyGraph } from '../fuzzy-set';

function makeSimpleGraph(): FuzzyGraph {
  return {
    rows: new Uint32Array([0, 1]),
    cols: new Uint32Array([1, 0]),
    vals: new Float32Array([1.0, 1.0]),
    nVertices: 2,
  };
}

function singleEdge(): FuzzyGraph {
  return {
    rows: new Uint32Array([0]),
    cols: new Uint32Array([1]),
    vals: new Float32Array([1.0]),
    nVertices: 2,
  };
}

/** Uniform RNG that counts its calls. */
function countingRng(): { rng: () => number; calls: () => number } {
  let calls = 0;
  let s = 12345;
  return {
    rng: () => {
      calls++;
      s = (s * 1103515245 + 12345) % 2147483648;
      return s / 2147483648;
    },
    calls: () => calls,
  };
}

describe('cpuSgd', () => {
  const params = findAB(0.1, 1.0);

  it('returns a Float32Array of length n * nComponents', () => {
    const n = 2;
    const nComponents = 2;
    const embedding = new Float32Array([1, 0, -1, 0]);
    const graph = makeSimpleGraph();
    const eps = computeEpochsPerSample(graph.vals, 10);

    const result = cpuSgd(embedding, graph, eps, n, nComponents, 10, params);
    expect(result).toBeInstanceOf(Float32Array);
    expect(result.length).toBe(n * nComponents);
  });

  it('modifies the embedding after optimization', () => {
    const n = 2;
    const nComponents = 2;
    const initial = new Float32Array([5, 0, -5, 0]);
    const embedding = new Float32Array(initial);
    const graph = makeSimpleGraph();
    const eps = computeEpochsPerSample(graph.vals, 50);

    cpuSgd(embedding, graph, eps, n, nComponents, 50, params);

    let changed = false;
    for (let i = 0; i < embedding.length; i++) {
      if (Math.abs(embedding[i] - initial[i]) > 1e-6) {
        changed = true;
        break;
      }
    }
    expect(changed).toBe(true);
  });

  it('attraction updates both head node i and tail node j symmetrically', () => {
    // umap-learn initialises epoch_of_next_sample to epochs_per_sample, so an
    // edge with period 1 first fires at epoch 1. Two epochs → exactly one
    // attractive step. gamma = 0 disables repulsion.
    const embedding = new Float32Array([5, 0, -5, 0]);
    cpuSgd(embedding, singleEdge(), [1.0], 2, 2, 2, { ...params, gamma: 0 });

    expect(embedding[0]).toBeLessThan(5);
    expect(embedding[2]).toBeGreaterThan(-5);
    expect(Math.abs(embedding[0] - 5)).toBeCloseTo(Math.abs(embedding[2] - -5), 5);
  });

  it('no edge fires in epoch 0', () => {
    const embedding = new Float32Array([5, 0, -5, 0]);
    cpuSgd(embedding, singleEdge(), [1.0], 2, 2, 1, params);
    expect(Array.from(embedding)).toEqual([5, 0, -5, 0]);
  });

  it('edges with epochsPerSample <= 0 never fire', () => {
    const embedding = new Float32Array([5, 0, -5, 0]);
    const { rng, calls } = countingRng();
    cpuSgd(embedding, singleEdge(), [-1], 2, 2, 20, params, undefined, rng);
    expect(Array.from(embedding)).toEqual([5, 0, -5, 0]);
    expect(calls()).toBe(0);
  });

  it('draws negative samples by epoch_of_next_negative_sample accrual', () => {
    // period 1, rate 4 → epochs_per_negative_sample 0.25, first due at 0.25.
    // Epoch 1: int((1 - 0.25) / 0.25) = 3 samples, next due at 1.0.
    // Epoch 2: int((2 - 1) / 0.25) = 4 samples.
    const { rng, calls } = countingRng();
    const embedding = new Float32Array([5, 0, -5, 0]);
    cpuSgd(
      embedding,
      singleEdge(),
      [1.0],
      2,
      2,
      3,
      { ...params, negativeSampleRate: 4 },
      undefined,
      rng
    );
    expect(calls()).toBe(7);
  });

  it('a sparser edge gets proportionally fewer negative samples', () => {
    // period 2, rate 5 → epochs_per_negative_sample 0.4; fires at epochs 2, 4, ...
    const { rng, calls } = countingRng();
    cpuSgd(new Float32Array([5, 0, -5, 0]), singleEdge(), [2.0], 2, 2, 11, params, undefined, rng);
    // 10 epochs' worth (epoch 10 is the last firing) at 5 per 2 epochs ≈ 25 -
    // the first 0.4 epoch, truncated per firing: 4 + 5 + 5 + 5 + 5 = 24.
    expect(calls()).toBe(24);
  });

  it('calls onProgress once per epoch, after the epoch', () => {
    const seen: number[] = [];
    cpuSgd(new Float32Array([5, 0, -5, 0]), singleEdge(), [1.0], 2, 2, 4, params, (e, total) => {
      expect(total).toBe(4);
      seen.push(e);
    });
    expect(seen).toEqual([0, 1, 2, 3]);
  });
});

describe('alphaSchedule', () => {
  it("follows umap-learn's compatibility schedule (first two epochs at the initial rate)", () => {
    expect(Array.from(alphaSchedule(1.0, 4))).toEqual([1, 1, 0.75, 0.5]);
    expect(Array.from(alphaSchedule(2.0, 2))).toEqual([2, 2]);
  });
});
