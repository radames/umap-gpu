import { describe, it, expect } from 'vitest';
import sgdShader from '../gpu/shaders/sgd.wgsl?raw';
import applyForcesShader from '../gpu/shaders/apply-forces.wgsl?raw';
import { sgdDispatchSize } from '../gpu/sgd';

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
