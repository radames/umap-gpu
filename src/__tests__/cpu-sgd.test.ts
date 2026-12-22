import { describe, it, expect } from 'vitest';
import { CpuSgdRun, alphaSchedule, cpuSgd, makeCurve, tablePow } from '../fallback/cpu-sgd';
import { makeRng } from '../rng';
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

describe('two-dimensional layouts', () => {
  const params = findAB(0.1, 1.0);
  const n = 40;
  const rng = makeRng(8);
  const nEdges = 300;
  const rows = Uint32Array.from({ length: nEdges }, () => Math.floor(rng() * n));
  const cols = Uint32Array.from({ length: nEdges }, () => Math.floor(rng() * n));
  const vals = Float32Array.from({ length: nEdges }, () => rng());
  const eps = computeEpochsPerSample(vals, 60);

  /** The same 2D layout run with a third coordinate that is 0 everywhere. */
  function run(dim: 2 | 3, start: Float32Array, train: Float32Array | null): Float32Array {
    const pad = (xy: Float32Array) =>
      dim === 2
        ? xy.slice()
        : Float32Array.from({ length: n * 3 }, (_, i) =>
            i % 3 === 2 ? 0 : xy[((i / 3) | 0) * 2 + (i % 3)]
          );
    const head = pad(start);
    const tail = train ? pad(train) : head;
    new CpuSgdRun(head, tail, rows, cols, eps, n, dim, 60, params, !train, makeRng(3)).runEpochs(
      60
    );
    if (dim === 2) return head;
    return Float32Array.from({ length: n * 2 }, (_, i) => head[(i >> 1) * 3 + (i & 1)]);
  }

  const box = (scale: number, seed: number) => {
    const r = makeRng(seed);
    return Float32Array.from({ length: n * 2 }, () => scale * r());
  };

  // 1e-21: squared distances are denormal or zero. 1e19: some overflow float32.
  for (const scale of [10, 0.01, 1e-21, 1e19]) {
    it(`match the general loop bit for bit (scale ${scale})`, () => {
      const start = box(scale, 1);
      start.copyWithin(2, 0, 2); // two coincident points
      expect(Array.from(run(2, start, null))).toEqual(Array.from(run(3, start, null)));
      const train = box(scale, 2);
      expect(Array.from(run(2, start, train))).toEqual(Array.from(run(3, start, train)));
    });
  }
});

describe('tablePow', () => {
  const float = new Float32Array(1);
  const bits = new Uint32Array(float.buffer);
  const fromBits = (u: number) => {
    bits[0] = u;
    return float[0];
  };

  it('agrees with Math.pow to 2e-15 over the normal float32 range', () => {
    // findAB gives exponents from 0.32 to 1.93.
    for (const b of [0.32, 0.79, findAB(0.1, 1).b, 1, 1.5, 1.93]) {
      const curve = makeCurve(1, b, 1);
      let worst = 0;
      for (let field = 1; field < 255; field++) {
        for (const mantissa of [0, 1, 2047, 2048, 4095, 4096, 0x2aaaaa, 0x555555, 0x7fffff]) {
          const x = fromBits(((field << 23) | mantissa) >>> 0);
          worst = Math.max(worst, Math.abs(tablePow(x, curve) / Math.pow(x, b) - 1));
        }
      }
      expect(worst).toBeLessThan(2e-15);
    }
  });

  it('leaves zero, denormal and non-finite values, and large exponents, to Math.pow', () => {
    const curve = makeCurve(1, 0.9, 1);
    for (const x of [0, fromBits(1), fromBits(0x7fffff), Infinity, NaN]) {
      expect(tablePow(x, curve)).toBe(-1);
    }
    expect(tablePow(2, makeCurve(1, 9, 1))).toBe(-1);
  });
});

describe('alphaSchedule', () => {
  it("follows umap-learn's compatibility schedule (first two epochs at the initial rate)", () => {
    expect(Array.from(alphaSchedule(1.0, 4))).toEqual([1, 1, 0.75, 0.5]);
    expect(Array.from(alphaSchedule(2.0, 2))).toEqual([2, 2]);
  });
});
