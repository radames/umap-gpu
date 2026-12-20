/**
 * Times the exact k-NN stage (`computeKnn`) on each backend, and the whole
 * `initializeFit()` (k-NN + graph + spectral init). Click "Run" for a default
 * table, or call `window.kb.knn(...)` / `window.kb.init(...)` from a script
 * (both take an optional metric, default 'euclidean').
 *
 * Used to choose `AUTO_GPU_KNN_MIN_WORK` (src/knn.ts).
 */
import { UMAP } from '../../src/index';
import { computeKnn, flattenRows, knnWork } from '../../src/knn';
import type { UMAPBackend, UMAPMetric } from '../../src/index';

function mulberry32(seed: number): () => number {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Ten Gaussian blobs of different sizes in `dim` dimensions. */
function blobs(n: number, dim: number, seed = 7): Float32Array[] {
  const rng = mulberry32(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const centres = Array.from({ length: 10 }, () =>
    Float32Array.from({ length: dim }, () => 12 * gauss())
  );
  const scales = Array.from({ length: 10 }, () => 0.6 + 1.4 * rng());
  return Array.from({ length: n }, () => {
    const c = Math.floor(rng() * 10);
    return Float32Array.from(centres[c], (v) => v + scales[c] * gauss());
  });
}

const median = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
const round = (x: number) => Math.round(x * 10) / 10;

/** Median time of `reps` searches for `k` neighbors (after one untimed warm-up). */
async function knn(
  n: number,
  dim: number,
  k: number,
  backend: UMAPBackend,
  reps = 3,
  metric: UMAPMetric = 'euclidean'
) {
  const train = flattenRows(blobs(n, dim), dim);
  const t0 = performance.now();
  const first = await computeKnn({ train, n, dim, k, backend, metric });
  const firstMs = performance.now() - t0;
  const times: number[] = [];
  for (let r = 0; r < reps; r++) {
    const t = performance.now();
    await computeKnn({ train, n, dim, k, backend, metric });
    times.push(performance.now() - t);
  }
  return {
    n,
    dim,
    k,
    backend,
    metric,
    ran: first.backend,
    work: knnWork(n, dim, null),
    firstMs: round(firstMs),
    ms: round(median(times)),
  };
}

/** Time of `initializeFit()` (k-NN + graph + spectral init), as in the demo. */
async function init(
  n: number,
  dim: number,
  backend: UMAPBackend,
  maxNeighbors = 50,
  metric: UMAPMetric = 'euclidean'
) {
  const data = blobs(n, dim);
  const umap = new UMAP({ nNeighbors: 15, maxNeighbors, backend, seed: 42, metric });
  const t = performance.now();
  await umap.initializeFit(data);
  const ms = performance.now() - t;
  umap.dispose();
  return { n, dim, backend, metric, ms: round(ms) };
}

const kb = { knn, init };
(window as unknown as { kb: typeof kb }).kb = kb;

const log = document.getElementById('log')!;
document.getElementById('run')!.addEventListener('click', async () => {
  log.textContent = 'n\tdim\tGPU ms\tCPU ms\n';
  for (const dim of [32, 384]) {
    for (const n of [500, 2000, 5000, 10000]) {
      const g = await knn(n, dim, 50, 'gpu').catch((e: Error) => ({ ms: e.message }));
      const c = await knn(n, dim, 50, 'cpu', 1);
      log.textContent += `${n}\t${dim}\t${g.ms}\t${c.ms}\n`;
    }
  }
});
