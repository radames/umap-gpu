/**
 * Real-time benchmark: CPU vs GPU SGD at small n.
 *
 * Measures what `backend: 'auto'` has to decide between, on a clustered
 * dataset with a shared, precomputed graph (brute-force k-NN; the k-NN search
 * and graph are the same for both backends and not timed):
 *
 * - `start`: starting a layout run (GPU: buffer creation and upload, with the
 *   pipelines already compiled; CPU: allocation);
 * - `full`: a whole fit's optimization, 500 epochs + reading the result;
 * - `frame`: one animation frame of a step() loop, `EPOCHS_PER_FRAME` epochs
 *   followed by reading the positions back (median over frames).
 *
 * Run with `npm run bench:realtime`. In Node the GPU is reached through the
 * `webgpu` package (Dawn); browser numbers differ, so treat the crossover as
 * an estimate for your hardware.
 */
import { describe, it, beforeAll } from 'vitest';
import { computeFuzzySimplicialSet } from '../src/fuzzy-set';
import { computeEpochsPerSample, findAB, pruneGraph } from '../src/umap';
import { LayoutRun } from '../src/layout-run';
import { makeRng } from '../src/rng';

const SIZES = [100, 250, 500, 1_000, 2_000, 4_000, 8_000, 16_000];
const DIM = 16;
const N_NEIGHBORS = 15;
const N_EPOCHS = 500;
const EPOCHS_PER_FRAME = 5;
const FRAMES = 40;
const { a, b } = findAB(0.1, 1.0);
const PARAMS = { a, b, gamma: 1.0, negativeSampleRate: 5, learningRate: 1.0 };

/** Gaussian blobs around 10 random centres. */
function makeClusters(n: number, dim: number, rng: () => number): Float32Array[] {
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const centres = Array.from({ length: 10 }, () =>
    Float32Array.from({ length: dim }, () => 20 * rng())
  );
  return Array.from({ length: n }, (_, i) => {
    const c = centres[i % centres.length];
    return Float32Array.from(c, (v) => v + gauss());
  });
}

function bruteForceKnn(rows: Float32Array[], k: number) {
  const n = rows.length;
  const dim = rows[0].length;
  const indices: number[][] = [];
  const distances: number[][] = [];
  const d2 = new Float64Array(n);
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const ri = rows[i];
    for (let j = 0; j < n; j++) {
      const rj = rows[j];
      let s = 0;
      for (let d = 0; d < dim; d++) s += (ri[d] - rj[d]) ** 2;
      d2[j] = j === i ? -1 : s;
      order[j] = j;
    }
    const top = Array.from(order)
      .sort((x, y) => d2[x] - d2[y])
      .slice(0, k);
    indices.push(top);
    distances.push(top.map((j) => (j === i ? 0 : Math.sqrt(d2[j]))));
  }
  return { indices, distances };
}

function median(xs: number[]): number {
  const s = [...xs].sort((p, q) => p - q);
  return s[Math.floor(s.length / 2)];
}

interface Row {
  n: number;
  edges: number;
  start: Record<string, number>;
  full: Record<string, number>;
  frame: Record<string, number>;
}
const rows: Row[] = [];

describe.sequential('real-time SGD: CPU vs GPU', () => {
  let gpuOk = false;

  beforeAll(async () => {
    gpuOk = (globalThis as Record<string, unknown>).__webGPUAvailable === true;
    if (!gpuOk) return;
    const { create } = await import('webgpu');
    Object.defineProperty(globalThis, 'navigator', {
      value: { gpu: create([]) },
      configurable: true,
      writable: true,
    });
  });

  for (const n of SIZES) {
    it(`n=${n}`, async () => {
      const rng = makeRng(1);
      const data = makeClusters(n, DIM, rng);
      const knn = bruteForceKnn(data, N_NEIGHBORS);
      const graph = pruneGraph(
        computeFuzzySimplicialSet(knn.indices, knn.distances, N_NEIGHBORS),
        N_EPOCHS
      );
      const epochsPerSample = computeEpochsPerSample(graph.vals, N_EPOCHS);
      const initial = Float32Array.from({ length: n * 2 }, () => 10 * rng());
      const config = (backend: 'cpu' | 'gpu') => ({
        graph,
        epochsPerSample,
        initial,
        nVertices: n,
        nComponents: 2,
        nEpochs: N_EPOCHS,
        params: PARAMS,
        rng: makeRng(2),
        backend,
      });

      const row: Row = { n, edges: graph.rows.length, start: {}, full: {}, frame: {} };
      const backends: Array<'cpu' | 'gpu'> = gpuOk ? ['cpu', 'gpu'] : ['cpu'];
      for (const backend of backends) {
        // Warm-up (JIT, GPU device and pipeline compilation).
        const warm = await LayoutRun.start(config(backend));
        await warm.runEpochs(20);
        await warm.read();
        warm.end();

        // Whole optimization, as fit() runs it.
        let t0 = performance.now();
        const run = await LayoutRun.start(config(backend));
        row.start[backend] = performance.now() - t0;
        while (run.live) await run.runEpochs(backend === 'gpu' ? 10 : 1);
        await run.read();
        row.full[backend] = performance.now() - t0;
        run.end();

        // Animation frames: a few epochs, then a readback to draw.
        const live = await LayoutRun.start(config(backend));
        const frames: number[] = [];
        for (let f = 0; f < FRAMES; f++) {
          t0 = performance.now();
          await live.runEpochs(EPOCHS_PER_FRAME);
          await live.read();
          frames.push(performance.now() - t0);
        }
        live.end();
        row.frame[backend] = median(frames);
      }
      rows.push(row);
      const fmt = (r: Record<string, number>) =>
        backends.map((k) => `${k} ${r[k].toFixed(2)}`).join(' / ');
      console.log(
        `n=${n} edges=${row.edges}  start ${fmt(row.start)} ms  ` +
          `full ${fmt(row.full)} ms  frame(${EPOCHS_PER_FRAME} ep) ${fmt(row.frame)} ms`
      );
    });
  }

  it('summary', () => {
    const f = (x: number | undefined) => (x === undefined ? '-' : x.toFixed(1)).padStart(9);
    console.log(
      `\n${'n'.padStart(7)} ${'edges'.padStart(8)} ${'full cpu'.padStart(9)} ${'full gpu'.padStart(9)}` +
        ` ${'frame cpu'.padStart(9)} ${'frame gpu'.padStart(9)}  (ms; frame = ${EPOCHS_PER_FRAME} epochs + readback)`
    );
    for (const r of rows) {
      console.log(
        `${String(r.n).padStart(7)} ${String(r.edges).padStart(8)} ${f(r.full.cpu)} ${f(r.full.gpu)}` +
          ` ${f(r.frame.cpu)} ${f(r.frame.gpu)}`
      );
    }
  });
});
