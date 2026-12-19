import { describe, it, expect } from 'vitest';
import sgdShader from '../gpu/shaders/sgd.wgsl?raw';
import applyForcesShader from '../gpu/shaders/apply-forces.wgsl?raw';

function forceScale(source: string): number {
  const match = source.match(/const\s+FORCE_SCALE\s*:\s*f32\s*=\s*([0-9.]+)\s*;/);
  expect(match, 'FORCE_SCALE declaration').not.toBeNull();
  return Number(match![1]);
}

describe('WGSL shaders', () => {
  it('quantize and dequantize forces with the same FORCE_SCALE', () => {
    expect(forceScale(sgdShader)).toBe(forceScale(applyForcesShader));
  });

  it('FORCE_SCALE leaves i32 headroom for >= 100k clipped contributions per coordinate', () => {
    // Each contribution is clipped to |grad| <= 4 before quantization.
    const perContribution = 4 * forceScale(sgdShader);
    expect(Math.floor(2 ** 31 / perContribution)).toBeGreaterThanOrEqual(100_000);
  });
});
