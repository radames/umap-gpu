/**
 * Warm re-fits of moving low-dimensional data, as in a live video: the time of
 * `initializeFit()` per neighbor option, the GPU time of each shader pass
 * (timestamp queries), and the recall of the lists against an exact search.
 *
 * Run with `npm run bench:refit`. In Node the GPU is reached through Dawn.
 */
import { beforeAll, it } from 'vitest';
import { UMAP } from '../src/umap';
import type { RefitOptions } from '../src/umap';
import { computeKnn } from '../src/knn';
import type { KnnLists } from '../src/knn';
import { ResidentKnn } from '../src/gpu/resident-knn';
import { picture } from './picture';

const K = 8;
const FRAMES = 12;
const GRIDS = [
  [160, 120],
  [256, 192],
];

const gpuTimes = new Map<string, number>();
let settle: () => Promise<void> = async () => {};

/** Time every compute pass by the entry point and constants of its pipeline. */
function instrument(device: GPUDevice) {
  const names = new WeakMap<GPUComputePipeline, string>();
  const createPipeline = device.createComputePipelineAsync.bind(device);
  device.createComputePipelineAsync = async (d) => {
    const pipeline = await createPipeline(d);
    names.set(pipeline, `${d.compute.entryPoint}${d.label ? ` ${d.label}` : ''}`);
    return pipeline;
  };
  const MAX = 2048;
  const set = device.createQuerySet({ type: 'timestamp', count: 2 * MAX });
  let used: string[] = [];
  const createEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (d) => {
    const encoder = createEncoder(d);
    const begin = encoder.beginComputePass.bind(encoder);
    encoder.beginComputePass = () => {
      if (used.length === MAX) return begin();
      const i = used.push('?') - 1;
      const pass = begin({
        timestampWrites: {
          querySet: set,
          beginningOfPassWriteIndex: 2 * i,
          endOfPassWriteIndex: 2 * i + 1,
        },
      });
      const setPipeline = pass.setPipeline.bind(pass);
      pass.setPipeline = (p) => {
        used[i] = names.get(p) ?? '?';
        setPipeline(p);
      };
      return pass;
    };
    return encoder;
  };
  settle = async () => {
    const { QUERY_RESOLVE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
    if (used.length === 0) return;
    const size = used.length * 16;
    const resolved = device.createBuffer({ size, usage: QUERY_RESOLVE | COPY_SRC });
    const staging = device.createBuffer({ size, usage: COPY_DST | MAP_READ });
    const encoder = createEncoder();
    encoder.resolveQuerySet(set, 0, used.length * 2, resolved, 0);
    encoder.copyBufferToBuffer(resolved, 0, staging, 0, size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const stamps = new BigUint64Array(staging.getMappedRange());
    used.forEach((name, i) => {
      const ms = Number(stamps[2 * i + 1] - stamps[2 * i]) / 1e6;
      gpuTimes.set(name, (gpuTimes.get(name) ?? 0) + ms);
    });
    used = [];
    resolved.destroy();
    staging.destroy();
  };
}

beforeAll(async () => {
  const { create } = await import('webgpu');
  const gpu = create([]);
  const requestAdapter = gpu.requestAdapter.bind(gpu);
  gpu.requestAdapter = async (options) => {
    const adapter = await requestAdapter(options);
    if (adapter && process.env.TIMESTAMPS) {
      const request = adapter.requestDevice.bind(adapter);
      adapter.requestDevice = async (d) => {
        const device = await request({ ...d, requiredFeatures: ['timestamp-query'] });
        instrument(device);
        return device;
      };
    }
    return adapter;
  };
  Object.defineProperty(globalThis, 'navigator', { value: { gpu }, configurable: true });
});

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1];

async function recall(model: UMAP, truth: KnnLists): Promise<number> {
  const { knn } = (model as unknown as { _knnStage: { knn: KnnLists | ResidentKnn } })._knnStage;
  const lists = knn instanceof ResidentKnn ? await knn.read() : knn;
  let hits = 0;
  for (let i = 0; i < truth.nRows; i++) {
    const found = new Set(lists.indices.subarray(i * lists.k, i * lists.k + K));
    for (let j = 1; j < K; j++) if (found.has(truth.indices[i * K + j])) hits++;
  }
  return hits / (truth.nRows * (K - 1));
}

const variants: Record<string, (t: number) => RefitOptions> = {
  search: () => ({ neighbors: 'search' }),
  'refine 1': () => ({ neighbors: 'refine', refineRounds: 1 }),
  'refine 4': () => ({ neighbors: 'refine', refineRounds: 4 }),
  '1 search in 5': (t) => ({ neighbors: t % 5 ? 'refine' : 'search', refineRounds: 4 }),
};

for (const [width, height] of GRIDS) {
  it(`${width}x${height}`, async () => {
    const n = width * height;
    const models = Object.keys(variants).map(
      () =>
        new UMAP({
          seed: 1,
          init: 'random',
          backend: 'gpu',
          graphBackend: 'gpu',
          nNeighbors: K,
          nEpochs: 10,
        })
    );
    const rows = Object.keys(variants).map((name) => ({
      name,
      ms: [] as number[],
      recall: [] as number[],
      gpu: new Map<string, number>(),
    }));
    for (let t = 0; t <= FRAMES; t++) {
      const data = picture(width, height, t);
      const truth = await computeKnn({ train: data, n, dim: 3, k: K, backend: 'gpu' });
      for (let v = 0; v < models.length; v++) {
        await settle();
        gpuTimes.clear();
        const options = variants[rows[v].name](t);
        const start = performance.now();
        await models[v].initializeFit({ data, dim: 3 }, { ...options, init: 'previous' });
        const ms = performance.now() - start;
        await settle();
        if (t === 0) continue;
        rows[v].ms.push(ms);
        rows[v].recall.push(await recall(models[v], truth));
        for (const [name, time] of gpuTimes) {
          rows[v].gpu.set(name, (rows[v].gpu.get(name) ?? 0) + time / FRAMES);
        }
      }
    }
    for (const r of rows) {
      const passes = [...r.gpu].map(([name, ms]) => `${name} ${ms.toFixed(1)}`).join(', ');
      console.log(
        `${width}x${height} ${r.name.padEnd(14)} median ${median(r.ms).toFixed(0)} ms, max ` +
          `${Math.max(...r.ms).toFixed(0)} ms, recall mean ` +
          `${(r.recall.reduce((a, b) => a + b, 0) / FRAMES).toFixed(3)} last ` +
          `${r.recall[FRAMES - 1].toFixed(3)}${passes ? ` | GPU ms: ${passes}` : ''}`
      );
    }
    for (const model of models) model.dispose();
  });
}
