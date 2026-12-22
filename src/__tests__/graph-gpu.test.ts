/**
 * `graphBackend: 'gpu'`: the fuzzy graph of the shader against fuzzy-set.ts,
 * and models that keep their neighbor lists and graph on the GPU.
 *
 * GPU tests are skipped when WebGPU is unavailable. navigator.gpu is installed
 * in this worker only.
 */
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

import { UMAP } from '../index';
import type { UMAPOptions } from '../index';
import { computeFuzzyGraphFromKnn } from '../fuzzy-set';
import type { FuzzyGraph } from '../fuzzy-set';
import { getGPUDevice, isDeviceLost } from '../gpu/device';
import { buildGpuGraph } from '../gpu/fuzzy-graph';
import type { GpuGraph } from '../gpu/fuzzy-graph';
import { ResidentKnn } from '../gpu/resident-knn';
import { computeKnn } from '../knn';
import type { KnnLists } from '../knn';
import type { UMAPMetric } from '../metric';
import { computeEpochsPerSample, pruneGraph } from '../umap';
import {
  clusteredIntegers,
  installWebGPU,
  knnPreservation,
  movingSurface,
  randomMatrix,
  rowsOf,
  trustworthiness,
} from './test-helpers';

const webGPUAvailable = (globalThis as Record<string, unknown>).__webGPUAvailable === true;

const n = 900;
const dim = 12;

const frame = (t: number, points = n) => movingSurface(t, points, dim);

interface Stages {
  _knnStage: { knn: KnnLists | ResidentKnn } | null;
  _graphStage: { graph: FuzzyGraph | null; gpu: GpuGraph | null } | null;
  _cpuGraph(stage: unknown, p: unknown): Promise<FuzzyGraph>;
  _params: unknown;
}
const stages = (model: UMAP) => model as unknown as Stages;
const onGpu = (model: UMAP) => ({
  knn: stages(model)._knnStage?.knn instanceof ResidentKnn,
  graph: !!stages(model)._graphStage?.gpu,
});

const quick: UMAPOptions = {
  seed: 3,
  init: 'random',
  nEpochs: 20,
  backend: 'gpu',
  graphBackend: 'gpu',
};
const refit = { neighbors: 'refine', init: 'previous' } as const;

describe('graphBackend', () => {
  it('rejects other values, changing nothing', () => {
    const bad = { graphBackend: 'auto' } as unknown as UMAPOptions;
    expect(() => new UMAP(bad)).toThrow(/graphBackend must be 'cpu' or 'gpu', got auto/);
    expect(() => new UMAP().setParams(bad)).toThrow(/graphBackend/);
  });

  it.each(['cpu', 'auto'] as const)(
    "changes nothing without a GPU layout (backend: '%s', no WebGPU)",
    async (backend) => {
      const saved = (globalThis.navigator as { gpu?: unknown } | undefined)?.gpu;
      expect(saved).toBeUndefined();
      const a = new UMAP({ ...quick, backend, graphBackend: 'cpu' });
      const b = new UMAP({ ...quick, backend });
      for (let t = 0; t < 2; t++) {
        await a.fit({ data: frame(t, 600), dim }, refit);
        await b.fit({ data: frame(t, 600), dim }, refit);
      }
      expect(b.embedding).toEqual(a.embedding);
      expect(onGpu(b)).toEqual({ knn: false, graph: false });
    }
  );
});

describe.skipIf(!webGPUAvailable)('fuzzy graph on the GPU', () => {
  let device: GPUDevice;
  let live = 0;

  beforeAll(async () => {
    await installWebGPU();
    await instrument();
  });

  /** Count the live buffers of the current device. */
  async function instrument() {
    device = (await getGPUDevice())!;
    const createBuffer = device.createBuffer.bind(device);
    device.createBuffer = (descriptor: GPUBufferDescriptor) => {
      const buffer = createBuffer(descriptor);
      let destroyed = false;
      live++;
      const destroy = buffer.destroy.bind(buffer);
      buffer.destroy = () => {
        if (!destroyed) live--;
        destroyed = true;
        destroy();
      };
      return buffer;
    };
  }

  beforeEach(() => {
    live = 0;
  });
  afterEach(() => vi.restoreAllMocks());

  /** Run `call` with the device failing to create its `failAt`-th bind group. */
  async function failingBindGroup(failAt: number, call: () => Promise<unknown>): Promise<void> {
    const createBindGroup = device.createBindGroup;
    let calls = 0;
    device.createBindGroup = (descriptor) => {
      if (++calls === failAt) throw new Error('injected failure');
      return createBindGroup.call(device, descriptor);
    };
    try {
      await call();
    } finally {
      device.createBindGroup = createBindGroup;
    }
  }

  async function read(buffer: GPUBuffer): Promise<ArrayBuffer> {
    const { COPY_DST, MAP_READ } = GPUBufferUsage;
    const staging = device.createBuffer({ size: buffer.size, usage: COPY_DST | MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = staging.getMappedRange().slice(0);
    staging.destroy();
    return out;
  }

  interface GraphCase {
    data: Float32Array;
    n: number;
    dim: number;
    k: number;
    /** Columns searched, at least `k`. */
    width?: number;
    metric?: UMAPMetric;
    localConnectivity?: number;
    setOpMixRatio?: number;
  }

  /**
   * Same edges, symmetric to the bit, with the CPU's weights and periods.
   * Edges within rounding of the pruning threshold may be on either side.
   */
  async function expectSameGraph(c: GraphCase): Promise<number> {
    const { data, n, dim, k, width = k, metric = 'euclidean' } = c;
    const { localConnectivity = 1, setOpMixRatio = 1 } = c;
    const lists = await computeKnn({ train: data, n, dim, k: width, metric, backend: 'cpu' });
    const angular = metric === 'cosine' || metric === 'correlation';
    const options = {
      localConnectivity,
      setOpMixRatio,
      disconnectionDistance: angular ? 2 : Infinity,
    };
    const epochs = 30;
    const full = computeFuzzyGraphFromKnn(lists, k, options);
    const cpu = pruneGraph(full, epochs);
    const periods = computeEpochsPerSample(cpu.vals, epochs);

    const graph = await buildGpuGraph(device, lists, { k, ...options });
    const max = full.vals.reduce((a, b) => Math.max(a, b), 0);
    expect(Math.abs(graph.maxWeight - max)).toBeLessThan(5e-5);
    if (max === 0) {
      graph.destroy();
      return 0;
    }
    const edges = await graph.schedule(epochs, epochs, 5, 7);
    const head = new Uint32Array(await read(edges.head));
    const tail = new Uint32Array(await read(edges.tail));
    const weight = new Float32Array(await read(graph.weights));
    const period = new Float32Array(await read(edges.period));
    const next = new Float32Array(await read(edges.next));
    const nextNegative = new Float32Array(await read(edges.nextNegative));
    const seeds = new Uint32Array(await read(edges.seeds));
    graph.destroy();
    for (const buffer of edges.owned) buffer.destroy();

    const slotOf = new Map<number, number>();
    let bad = 0;
    for (let s = 0; s < edges.count; s++) {
      if (!(period[s] > 0)) {
        if (period[s] !== -1) bad++;
        continue;
      }
      const key = head[s] * n + tail[s];
      if (slotOf.has(key) || head[s] === tail[s] || head[s] >= n || tail[s] >= n) bad++;
      if (next[s] !== period[s] || Math.abs(nextNegative[s] * 5 - period[s]) > 1e-4) bad++;
      slotOf.set(key, s);
    }
    for (const [, s] of slotOf) {
      const r = slotOf.get(tail[s] * n + head[s]);
      if (r === undefined || weight[r] !== weight[s] || period[r] !== period[s]) bad++;
    }
    expect(bad).toBe(0);
    const used = [...slotOf.values()].map((s) => seeds[s]);
    expect(new Set(used).size).toBeGreaterThan(used.length * 0.999);

    const threshold = max / epochs;
    let common = 0;
    let weightError = 0;
    let periodError = 0;
    let far = 0;
    for (let e = 0; e < cpu.vals.length; e++) {
      const s = slotOf.get(cpu.rows[e] * n + cpu.cols[e]);
      if (s === undefined) {
        if (cpu.vals[e] - threshold > 1e-5) far++;
        continue;
      }
      common++;
      weightError = Math.max(weightError, Math.abs(weight[s] - cpu.vals[e]));
      periodError = Math.max(periodError, Math.abs(period[s] / periods[e] - 1));
    }
    expect(far).toBe(0);
    expect(slotOf.size - common).toBeLessThanOrEqual(2);
    expect(weightError).toBeLessThan(5e-5);
    expect(periodError).toBeLessThan(1e-3);
    return common;
  }

  const metrics = ['euclidean', 'cosine', 'correlation', 'manhattan'] as const;
  for (const metric of metrics) {
    it(`matches the CPU over localConnectivity and setOpMixRatio (${metric})`, async () => {
      const data = frame(0);
      for (const localConnectivity of [1e-5, 0.5, 1, 1.5, 3, 40]) {
        for (const setOpMixRatio of [0, 0.3, 0.5, 1]) {
          const c = { data, n, dim, k: 15, metric, localConnectivity, setOpMixRatio };
          expect(await expectSameGraph(c)).toBeGreaterThan(n);
        }
      }
      expect(live).toBe(0);
    });
  }

  it.each([
    [2, 2],
    [3, 9],
    [15, 20],
    [80, 80],
  ])('matches the CPU for k = %i in lists of %i', async (k, width) => {
    await expectSameGraph({ data: frame(0), n, dim, k, width });
  });

  it('matches the CPU with duplicates, ties and few points', async () => {
    const same = new Float32Array(40 * 3).fill(2);
    const doubled = randomMatrix(300, 4, 2);
    doubled.copyWithin(150 * 4, 0, 150 * 4);
    for (const metric of metrics) {
      await expectSameGraph({ data: clusteredIntegers(700, 6, 4), n: 700, dim: 6, k: 15, metric });
      await expectSameGraph({ data: doubled, n: 300, dim: 4, k: 10, metric });
      await expectSameGraph({ data: same, n: 40, dim: 3, k: 10, metric });
      await expectSameGraph({ data: randomMatrix(3, 4, 1), n: 3, dim: 4, k: 2, metric });
    }
  });

  it('drops the links at angular distance 2, and handles zero-norm rows', async () => {
    // Two opposite bundles of parallel rows, then zero rows.
    const opposite = new Float32Array(60 * 2);
    for (let i = 0; i < 24; i++) opposite.fill(i % 2 ? i + 1 : -i - 1, i * 2, i * 2 + 2);
    const c = { data: opposite, n: 60, dim: 2, k: 30 };
    await expectSameGraph({ ...c, metric: 'cosine' });
    await expectSameGraph({ data: opposite.slice(0, 48), n: 24, dim: 2, k: 20, metric: 'cosine' });
    await expectSameGraph({ ...c, metric: 'correlation' });
    // Every link is at distance 2.
    const pair = Float32Array.of(1, 1, -1, -1);
    expect(await expectSameGraph({ data: pair, n: 2, dim: 2, k: 2, metric: 'cosine' })).toBe(0);
  });

  it('rejects lists that some rows of a search never reached', async () => {
    const lists = await computeKnn({ train: frame(0), n, dim, k: 15, backend: 'cpu' });
    lists.indices.fill(0, 600 * 15);
    const options = {
      k: 15,
      localConnectivity: 1,
      setOpMixRatio: 1,
      disconnectionDistance: Infinity,
    };
    await expect(buildGpuGraph(device, lists, options)).rejects.toThrow(/600 and 900 of 900/);
    expect(live).toBe(0);
  });

  it('repeats a seeded sequence of calls, however it is stepped', async () => {
    async function run(chunk: number) {
      const model = new UMAP(quick);
      const out: (Float32Array | null)[] = [];
      for (let t = 0; t < 4; t++) {
        const input = { data: frame(t), dim };
        const options = { ...refit, neighbors: t === 3 ? ('reuse' as const) : refit.neighbors };
        if (chunk === 0) await model.fit(input, options);
        else {
          await model.initializeFit(input, options);
          while (!model.isFinished) await model.step(chunk);
        }
        expect(model.activeBackend).toBe('gpu');
        expect(onGpu(model)).toEqual({ knn: t > 0, graph: true });
        out.push(model.embedding);
      }
      model.dispose();
      return out;
    }
    const expected = await run(0);
    expect(await run(0)).toEqual(expected);
    expect(await run(7)).toEqual(expected);
  });

  it.each(metrics)('refines to the lists and quality of the CPU graph (%s)', async (metric) => {
    const models = (['cpu', 'gpu'] as const).map(
      (graphBackend) => new UMAP({ ...quick, init: 'spectral', metric, graphBackend })
    );
    const last = 6;
    for (const model of models) {
      for (let t = 0; t <= last; t++) await model.fit({ data: frame(t), dim }, refit);
    }
    const [cpu, gpu] = models;
    expect(gpu.activeKnnAlgorithm).toBe('refined');
    const kept = stages(gpu)._knnStage!.knn as ResidentKnn;
    expect(await kept.read()).toEqual(stages(cpu)._knnStage!.knn);

    // The CPU graph, on request, is the one the other model has.
    const graph = await stages(gpu)._cpuGraph(stages(gpu)._graphStage, stages(gpu)._params);
    expect(graph).toEqual(stages(cpu)._graphStage!.graph);

    const truth = rowsOf(frame(last), dim);
    const [a, b] = models.map((m) => rowsOf(m.embedding!, 2));
    if (metric === 'euclidean') {
      expect(trustworthiness(truth, b, 15)).toBeGreaterThan(trustworthiness(truth, a, 15) - 0.01);
      expect(knnPreservation(truth, b, 15)).toBeGreaterThan(knnPreservation(truth, a, 15) - 0.04);
    }
    const spans = [a, b].map((e) => {
      const x = e.map((r) => r[0]);
      const y = e.map((r) => r[1]);
      return Math.hypot(Math.max(...x) - Math.min(...x), Math.max(...y) - Math.min(...y));
    });
    expect(spans[1] / spans[0]).toBeGreaterThan(0.7);
    expect(spans[1] / spans[0]).toBeLessThan(1.4);
    for (const model of models) model.dispose();
  });

  it('starts from the spectral initialisation of the CPU graph', async () => {
    const options = { ...quick, init: 'spectral' as const };
    const model = new UMAP(options);
    const cpu = new UMAP({ ...options, graphBackend: 'cpu' });
    await model.fit({ data: frame(0), dim });
    await cpu.fit({ data: frame(0), dim });
    expect(model.embedding).toEqual(cpu.embedding);
    expect(onGpu(model).graph).toBe(false);
    await model.fit({ data: frame(1), dim }, refit);
    expect(onGpu(model)).toEqual({ knn: true, graph: true });
    // A cold layout over the lists on the GPU.
    model.setParams({ init: 'spectral' });
    await model.initializeFit();
    expect(stages(model)._graphStage!.graph).not.toBeNull();
    while (!model.isFinished) await model.step(10);
    model.dispose();
    await model.initializeFit({ data: frame(0), dim });
    model.dispose();
  });

  it('applies setParams() and transform() to a model on the GPU', async () => {
    const model = new UMAP(quick);
    const cpu = new UMAP({ ...quick, graphBackend: 'cpu' });
    for (const m of [model, cpu]) {
      await m.fit({ data: frame(0), dim });
      await m.fit({ data: frame(1), dim }, refit);
    }
    const queries = { data: frame(1).slice(0, 60 * dim), dim };
    const placed = await model.transform(queries);
    let error = 0;
    for (let i = 0; i < 60; i++) {
      const dx = placed[2 * i] - model.embedding![2 * i];
      const dy = placed[2 * i + 1] - model.embedding![2 * i + 1];
      error += Math.hypot(dx, dy) / 60;
    }
    expect(error).toBeLessThan(1);

    const finish = async (m: UMAP) => {
      while (!m.isFinished) await m.step(10);
    };
    const graphBefore = stages(model)._graphStage;
    model.setParams({ minDist: 0.3 });
    await finish(model);
    expect(stages(model)._graphStage).toBe(graphBefore);
    model.setParams({ setOpMixRatio: 0.5, nNeighbors: 10 });
    expect(model.isFinished).toBe(false);
    await finish(model);
    expect(stages(model)._graphStage).not.toBe(graphBefore);
    expect(onGpu(model)).toEqual({ knn: true, graph: true });

    // Back to the CPU: the lists are read once, the graph is the CPU's.
    cpu.setParams({ setOpMixRatio: 0.5, nNeighbors: 10 });
    await finish(cpu);
    model.setParams({ graphBackend: 'cpu' });
    expect(model.isFinished).toBe(false);
    await finish(model);
    expect(stages(model)._graphStage!.graph).toEqual(stages(cpu)._graphStage!.graph);
    model.setParams({ backend: 'cpu', graphBackend: 'gpu' });
    await finish(model);
    expect(model.activeBackend).toBe('cpu');

    // Wider lists: refined from a readback, or searched again.
    model.setParams({ backend: 'gpu', nNeighbors: 14 });
    await model.fit({ data: frame(2), dim }, refit);
    expect(onGpu(model)).toEqual({ knn: true, graph: true });
    model.setParams({ nNeighbors: 30 });
    await finish(model);
    expect(model.activeKnnAlgorithm).toBe('exact');
    model.dispose();
    cpu.dispose();
    await Promise.resolve();
    await model.getEmbedding();
    expect(live).toBe(0);
  });

  it('uses the CPU graph for localConnectivity 0 and runs nothing for no epochs', async () => {
    const zero = new UMAP({ ...quick, localConnectivity: 0 });
    const cpu = new UMAP({ ...quick, localConnectivity: 0, graphBackend: 'cpu' });
    await zero.fit({ data: frame(0), dim });
    await cpu.fit({ data: frame(0), dim });
    expect(zero.embedding).toEqual(cpu.embedding);
    const none = new UMAP({ ...quick, nEpochs: 0 });
    await none.fit({ data: frame(0), dim });
    expect(none.isFinished).toBe(true);
    // Points with no link at all.
    const far = new UMAP({ ...quick, metric: 'cosine' });
    await far.fit({ data: Float32Array.of(1, 1, -1, -1, 2, 2), dim: 2 });
    await far.fit({ data: Float32Array.of(1, 1, -1, -1), dim: 2 });
    expect(far.isFinished).toBe(true);
    expect(far.totalEpochs).toBe(0);
    for (const m of [zero, cpu, none, far]) m.dispose();
  });

  it('keeps a bounded number of buffers and frees them all in dispose()', async () => {
    const model = new UMAP(quick);
    const counts: number[] = [];
    for (let t = 0; t < 5; t++) {
      await model.fit({ data: frame(t), dim }, refit);
      counts.push(live);
    }
    // Three for the graph, two for the lists.
    expect(counts).toEqual([3, 5, 5, 5, 5]);
    // During a call in progress too.
    const running = model.fit({ data: frame(6), dim }, refit);
    await Promise.resolve();
    await Promise.resolve();
    model.dispose();
    await expect(running).rejects.toThrow(/disposed during this call/);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(live).toBe(0);
    await model.initializeFit({ data: frame(7), dim }, refit);
    const stepping = model.step(20);
    await Promise.resolve();
    model.dispose();
    model.dispose();
    await stepping.catch(() => undefined);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(live).toBe(0);
  });

  it('stays disposed when dispose() is called during a call', async () => {
    const calls: ((model: UMAP) => Promise<unknown>)[] = [
      (model) => model.fit({ data: frame(2), dim }, refit),
      (model) => model.initializeFit({ data: frame(2), dim }, refit),
      // These start a layout over the cached stages.
      (model) => model.initializeFit(),
      (model) => model.setParams({ minDist: 0.4 }).step(),
      (model) => model.setParams({ setOpMixRatio: 0.4 }).step(),
    ];
    for (const call of calls) {
      for (const wait of [0, 1, 4]) {
        const model = new UMAP(quick);
        await model.fit({ data: frame(0), dim });
        await model.fit({ data: frame(1), dim }, refit);
        const { embedding } = model;
        const running = expect(call(model)).rejects.toThrow(/dispose|ended|initializeFit/);
        for (let i = 0; i < wait; i++) await Promise.resolve();
        model.dispose();
        await running;
        expect(onGpu(model)).toEqual({ knn: false, graph: false });
        expect(model.activeBackend).toBeNull();
        expect(model.embedding).toBe(embedding);
        await new Promise((resolve) => setTimeout(resolve, 0));
        expect(live).toBe(0);
      }
    }
  });

  it('leaves the model as it was when a re-fit is aborted or fails', async () => {
    const model = new UMAP(quick);
    await model.fit({ data: frame(0), dim }, refit);
    await model.fit({ data: frame(1), dim }, refit);
    const before = { embedding: model.embedding, live };
    const { _knnStage, _graphStage } = stages(model);

    for (const epoch of [9, 19]) {
      const controller = new AbortController();
      const aborted = model.fit(
        { data: frame(2), dim },
        {
          ...refit,
          signal: controller.signal,
          onProgress: (e) => (e === epoch ? controller.abort() : undefined),
        }
      );
      await expect(aborted).rejects.toThrow(/abort/i);
      expect(live).toBe(before.live);
    }
    const early = new AbortController();
    const call = model.fit({ data: frame(2), dim }, { ...refit, signal: early.signal });
    setTimeout(() => early.abort(), 0);
    await expect(call).rejects.toThrow(/abort/i);

    for (const failAt of [1, 3, 4, 5, 6]) {
      await failingBindGroup(failAt, async () => {
        await expect(model.fit({ data: frame(2), dim }, refit)).rejects.toThrow(/injected/);
      });
      expect(live).toBe(before.live);
    }
    expect(model.embedding).toBe(before.embedding);
    expect(stages(model)._knnStage).toBe(_knnStage);
    expect(stages(model)._graphStage).toBe(_graphStage);
    await model.fit({ data: frame(2), dim }, refit);
    expect(onGpu(model)).toEqual({ knn: true, graph: true });
    model.dispose();
  });

  it("falls back to the CPU at every stage under backend 'auto'", async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const model = new UMAP({ ...quick, backend: 'auto' });
    await model.fit({ data: frame(0), dim }, refit);
    // Bind groups: two for the k-NN, two for the graph, one for the schedule.
    for (const [failAt, message] of [
      [1, /k-NN/],
      [3, /fuzzy graph/],
      [5, /SGD/],
      [6, /SGD/],
    ] as const) {
      warn.mockClear();
      await failingBindGroup(failAt, () => model.fit({ data: frame(failAt), dim }, refit));
      expect(warn.mock.calls.map((c) => String(c[0])).join()).toMatch(message);
      expect(model.embedding!.every(Number.isFinite)).toBe(true);
      expect(model.activeKnnAlgorithm).toBe('refined');
      expect(model.activeBackend).toBe(failAt < 5 ? 'gpu' : 'cpu');
      // The next call is back on the GPU.
      warn.mockClear();
      await model.fit({ data: frame(failAt + 1), dim }, refit);
      expect(onGpu(model)).toEqual({ knn: true, graph: true });
      expect(warn).not.toHaveBeenCalled();
    }
    // Mid-run: the CPU continues over the same edges.
    await model.initializeFit({ data: frame(9), dim }, refit);
    await model.step(10);
    const submit = vi.spyOn(device.queue, 'submit').mockImplementationOnce(() => {
      throw new Error('injected failure');
    });
    expect(await model.step(5)).toBe(15);
    submit.mockRestore();
    expect(model.activeBackend).toBe('cpu');
    while (!model.isFinished) await model.step(5);
    expect(model.embedding!.every(Number.isFinite)).toBe(true);
    model.dispose();
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(live).toBe(0);
  });

  // Last: it replaces the shared device.
  it('survives a lost device', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const lose = async () => {
      const lost = device;
      lost.destroy();
      await lost.lost;
      await Promise.resolve();
      expect(isDeviceLost(lost)).toBe(true);
      await instrument();
      expect(device).not.toBe(lost);
    };
    const model = new UMAP(quick);
    const prepare = async () => {
      await model.fit({ data: frame(0), dim }, refit);
      await model.fit({ data: frame(1), dim }, refit);
      expect(onGpu(model)).toEqual({ knn: true, graph: true });
    };

    await prepare();
    await lose();
    expect(model.isFinished).toBe(true);
    expect((await model.transform({ data: frame(1).slice(0, 5 * dim), dim })).length).toBe(10);
    // New data: the lists are gone, so its neighbors are searched.
    await model.fit({ data: frame(2), dim }, refit);
    expect(model.activeKnnAlgorithm).toBe('exact');
    expect(onGpu(model).graph).toBe(true);

    // Same data, another graph or layout: searched in the model's copy.
    for (const change of [{ minDist: 0.4 }, { setOpMixRatio: 0.7 }, { graphBackend: 'cpu' }]) {
      await prepare();
      await lose();
      model.setParams(change as UMAPOptions);
      while (!model.isFinished) await model.step(10);
      expect(model.activeBackend).toBe('gpu');
      expect(model.embedding!.every(Number.isFinite)).toBe(true);
    }
    expect(warn).toHaveBeenCalled();
    model.dispose();
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
});
