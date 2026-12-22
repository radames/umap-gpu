import { describe, it, expect } from 'vitest';
import sgdShader from '../gpu/shaders/sgd.wgsl?raw';
import applyForcesShader from '../gpu/shaders/apply-forces.wgsl?raw';
import { isSymmetricGraph, sgdDispatchSize } from '../gpu/sgd';
import { computeFuzzySimplicialSet } from '../fuzzy-set';
import { computeEpochsPerSample, pruneGraph } from '../umap';
import { makeRng } from '../rng';
import { exactKnn } from './test-helpers';

function forceScale(source: string): number {
  const match = source.match(/const\s+FORCE_SCALE\s*:\s*f32\s*=\s*([0-9.]+)\s*;/);
  expect(match, 'FORCE_SCALE declaration').not.toBeNull();
  return Number(match![1]);
}

describe('WGSL shaders', () => {
  it('uses matching per-epoch uniforms in both dispatches', () => {
    const params = (s: string) => s.match(/struct Params\s*\{[^}]+\}/)?.[0];
    expect(params(sgdShader)).toBeDefined();
    expect(params(sgdShader)).toEqual(params(applyForcesShader));
  });

  it('covers large graphs without exceeding either workgroup dimension', () => {
    const limit = 65_535;
    expect(sgdDispatchSize(256 * limit, limit)).toEqual([limit, 1]);
    expect(sgdDispatchSize(256 * limit + 1, limit)).toEqual([32768, 2]);
    const [x, y] = sgdDispatchSize(100_000_000, limit);
    expect(x).toBeLessThanOrEqual(limit);
    expect(y).toBeLessThanOrEqual(limit);
    expect(x * y * 256).toBeGreaterThanOrEqual(100_000_000);
    expect(() => sgdDispatchSize(1025, 2)).toThrow(/workgroup limit/);
  });

  it('quantize and dequantize forces with the same FORCE_SCALE', () => {
    expect(forceScale(sgdShader)).toBe(forceScale(applyForcesShader));
  });

  it('FORCE_SCALE leaves i32 headroom for >= 100k clipped contributions per coordinate', () => {
    // Each contribution is clipped to |grad| <= 4 before quantization.
    const perContribution = 4 * forceScale(sgdShader);
    expect(Math.floor(2 ** 31 / perContribution)).toBeGreaterThanOrEqual(100_000);
  });
});

describe('isSymmetricGraph', () => {
  const bits = (eps: ArrayLike<number>) => new Uint32Array(Float32Array.from(eps).buffer);
  const check = (head: number[], tail: number[], eps: number[]) =>
    isSymmetricGraph(Uint32Array.from(head), Uint32Array.from(tail), bits(eps));

  it('requires every edge to have its reverse with the same period, in any order', () => {
    expect(check([0, 0, 1, 2], [1, 2, 0, 0], [1, 2, 1, 2])).toBe(true);
    expect(check([2, 0, 1, 0], [0, 1, 0, 2], [2, 1, 1, 2])).toBe(true);
    expect(check([], [], [])).toBe(true);
    expect(check([0, 0, 1, 2], [1, 2, 0, 0], [1, 2, 1, 3])).toBe(false); // period
    expect(check([0, 0, 1], [1, 2, 0], [1, 1, 1])).toBe(false); // missing (2, 0)
    expect(check([0, 1, 2], [1, 2, 0], [1, 1, 1])).toBe(false); // directed ring
    expect(check([0, 0, 1], [1, 1, 0], [1, 1, 1])).toBe(false); // duplicate one way
  });

  it('detects one missing or altered reverse edge anywhere in a graph', () => {
    const n = 40;
    const head: number[] = [];
    const tail: number[] = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i !== j && (i + j) % 3 === 0) {
          head.push(i);
          tail.push(j);
        }
      }
    }
    const eps = head.map((i, e) => 1 + ((i * tail[e]) % 17) / 7);
    expect(check(head, tail, eps)).toBe(true);
    for (let e = 0; e < head.length; e++) {
      const others = (a: number[]) => a.filter((_, i) => i !== e);
      expect(check(others(head), others(tail), others(eps))).toBe(false);
      expect(check(head, tail, eps.with(e, eps[e] + 1e-6))).toBe(false);
    }
  });

  it('holds for the pruned fuzzy graph at any setOpMixRatio', () => {
    const rng = makeRng(3);
    const n = 300;
    const points = Array.from({ length: n }, () => Array.from({ length: 4 }, () => rng()));
    const { indices, distances } = exactKnn(points, 12);
    for (const mix of [0, 0.1, 0.3, 0.5, 0.77, 1]) {
      const graph = computeFuzzySimplicialSet(indices, distances, 12, mix);
      for (const nEpochs of [11, 50, 500]) {
        const { rows, cols, vals } = pruneGraph(graph, nEpochs);
        expect(rows.length).toBeGreaterThan(0);
        const eps = computeEpochsPerSample(vals, nEpochs);
        expect(isSymmetricGraph(rows, cols, bits(eps))).toBe(true);
      }
    }
  });
});
