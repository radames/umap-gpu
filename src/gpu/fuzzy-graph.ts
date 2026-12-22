import { FLT_MAX } from '../input.js';
import type { KnnLists } from '../knn.js';
import {
  dispatchKnn,
  MAX_DISPATCH_WORK,
  MAX_QUEUED_WORK,
  rowsPerDispatch,
  runGpuBatches,
  uploadStorage,
  type CreateBuffer,
} from './batches.js';
import { getGraphPipelines, isDeviceLost } from './device.js';
import type { GraphPipelines } from './device.js';
import { ResidentKnn } from './resident-knn.js';

/** What the graph depends on besides the lists; see `computeFuzzyGraphFromKnn`. @internal */
export interface GpuGraphOptions {
  /** Columns of the lists to use, the point itself included. */
  k: number;
  /** Greater than 0: see `strengths` in fuzzy-graph.wgsl. */
  localConnectivity: number;
  setOpMixRatio: number;
  disconnectionDistance: number;
}

/**
 * Edges of one layout run in GPU buffers, one element per edge slot; slots with
 * a period of -1 hold no edge. `owned` are the buffers made for this run, which
 * it destroys.
 *
 * @internal
 */
export interface GpuEdges {
  count: number;
  head: GPUBuffer;
  tail: GPUBuffer;
  period: GPUBuffer;
  next: GPUBuffer;
  nextNegative: GPUBuffer;
  seeds: GPUBuffer;
  /** Both directions of every edge are present, with equal period bits. */
  symmetric: boolean;
  owned: GPUBuffer[];
}

const PARAMS_BYTES = 80;

/** Dispatches of one pass over all points, waiting when much work is queued. */
class RowPasses {
  private queued = 0;

  constructor(
    private readonly device: GPUDevice,
    private readonly n: number,
    private readonly params: GPUBuffer,
    private readonly data: Uint32Array<ArrayBuffer>
  ) {}

  *run(
    pipeline: GPUComputePipeline,
    bindings: [number, GPUBuffer][],
    rowWork: number
  ): Generator<Promise<unknown>, void> {
    const { device, n } = this;
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [[0, this.params] as const, ...bindings].map(([binding, buffer]) => ({
        binding,
        resource: { buffer },
      })),
    });
    const maxGroups = device.limits.maxComputeWorkgroupsPerDimension;
    const batch = rowsPerDispatch(maxGroups, MAX_DISPATCH_WORK / rowWork);
    for (let offset = 0; offset < n; offset += batch) {
      if (this.queued >= MAX_QUEUED_WORK) {
        yield device.queue.onSubmittedWorkDone();
        this.queued = 0;
      }
      const rows = Math.min(n - offset, batch);
      this.queued += rows * rowWork;
      this.data[3] = offset;
      device.queue.writeBuffer(this.params, 0, this.data);
      dispatchKnn(device, pipeline, group, rows);
    }
  }
}

/**
 * The unpruned fuzzy graph of a training set in GPU buffers: the counterpart of
 * `computeFuzzyGraphFromKnn`, with the same edges in another order and weights
 * equal up to float32 rounding. Owns its buffers until `destroy()`.
 *
 * @internal
 */
export class GpuGraph {
  private destroyed = false;

  constructor(
    readonly device: GPUDevice,
    private readonly pipelines: GraphPipelines,
    readonly nVertices: number,
    private readonly k: number,
    readonly head: GPUBuffer,
    readonly tail: GPUBuffer,
    readonly weights: GPUBuffer,
    /** Largest weight; 0 if the graph has no edge. */
    readonly maxWeight: number
  ) {}

  /** Edge slots, empty ones included. */
  get slots(): number {
    return 2 * (this.k - 1) * this.nVertices;
  }

  /** Whether the buffers can still be used. */
  get usable(): boolean {
    return !this.destroyed && !isDeviceLost(this.device);
  }

  /**
   * Prune the edges below `maxWeight / pruneEpochs` and compute the sampling
   * schedule of the others for a run of `nEpochs`, as `pruneGraph` and
   * `computeEpochsPerSample` do. `salt` selects the random stream of the
   * negative samples.
   */
  async schedule(
    nEpochs: number,
    pruneEpochs: number,
    negativeSampleRate: number,
    salt: number
  ): Promise<GpuEdges> {
    const { device, nVertices: n, k, slots, head, tail, weights } = this;
    const data = new Uint32Array(PARAMS_BYTES / 4);
    const floats = new Float32Array(data.buffer);
    data.set([n, 0, k]);
    floats[12] = this.maxWeight / pruneEpochs;
    floats[13] = this.maxWeight;
    floats[14] = nEpochs;
    floats[15] = negativeSampleRate;
    data[16] = salt;
    const pipeline = this.pipelines.schedule;
    const owned = await runGpuBatches(device, function* (create) {
      const { STORAGE, COPY_SRC, UNIFORM, COPY_DST } = GPUBufferUsage;
      const made = Array.from({ length: 4 }, () => create(slots * 4, STORAGE | COPY_SRC));
      const passes = new RowPasses(device, n, create(PARAMS_BYTES, UNIFORM | COPY_DST), data);
      const buffers = [head, tail, weights, ...made];
      yield* passes.run(
        pipeline,
        buffers.map((buffer, i) => [5 + i, buffer]),
        slots / n
      );
      return made;
    });
    const [period, next, nextNegative, seeds] = owned;
    return {
      count: slots,
      head,
      tail,
      period,
      next,
      nextNegative,
      seeds,
      symmetric: true,
      owned,
    };
  }

  destroy(): void {
    this.destroyed = true;
    for (const buffer of [this.head, this.tail, this.weights]) buffer.destroy();
  }
}

/**
 * Build the graph from neighbor lists on either side. Rejects if the lists do
 * not fit the device, or if the counters kept by the shader show that it did
 * not process every point.
 *
 * @internal
 */
export async function buildGpuGraph(
  device: GPUDevice,
  lists: KnnLists | ResidentKnn,
  options: GpuGraphOptions,
  signal?: AbortSignal
): Promise<GpuGraph> {
  const { nRows: n, k: width } = lists;
  const { k, localConnectivity, setOpMixRatio, disconnectionDistance } = options;
  const slotBytes = 2 * (k - 1) * n * 4;
  const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  if (Math.max(slotBytes, n * width * 4) > limit) {
    throw new Error(`the fuzzy graph exceeds this device's ${limit}-byte storage buffer limit`);
  }
  const pipelines = await getGraphPipelines(device);
  signal?.throwIfAborted();

  const data = new Uint32Array(PARAMS_BYTES / 4);
  const floats = new Float32Array(data.buffer);
  const localIndex = Math.floor(localConnectivity);
  const interpolation = localConnectivity - localIndex;
  const resident = lists instanceof ResidentKnn;
  data.set([n, width, k, 0, resident ? lists.conversion : 0]);
  floats[5] = Math.log2(k);
  data[6] = Math.min(localIndex, n);
  floats[7] = interpolation;
  data[8] = localIndex === 0 || interpolation > 1e-5 ? 1 : 0;
  floats[9] = localConnectivity;
  floats[10] = Math.min(disconnectionDistance, FLT_MAX);
  floats[11] = setOpMixRatio;

  const stats = new Uint32Array(4);
  const [head, tail, weights] = await runGpuBatches(device, build, signal);
  const [maxBits, far, ...done] = stats;
  const graph = new GpuGraph(
    device,
    pipelines,
    n,
    k,
    head,
    tail,
    weights,
    new Float32Array(Uint32Array.of(maxBits).buffer)[0]
  );
  if (done.some((rows) => rows !== n)) {
    graph.destroy();
    throw new Error(`the GPU processed ${done.join(' and ')} of ${n} points`);
  }
  if (far > 0 && resident) {
    // Angular distances this close to 2 decide whether a link exists. The CPU
    // measures them again on the original rows.
    graph.destroy();
    return buildGpuGraph(device, await lists.read(), options, signal);
  }
  return graph;

  function* build(create: CreateBuffer): Generator<Promise<unknown>, GPUBuffer[]> {
    const { STORAGE, COPY_SRC, COPY_DST, UNIFORM, MAP_READ } = GPUBufferUsage;
    const ids = resident ? lists.ids : uploadStorage(create, lists.indices);
    const distances = resident ? lists.distances : uploadStorage(create, lists.distances);
    const strength = create(n * k * 4, STORAGE);
    const counters = create(stats.byteLength, STORAGE | COPY_SRC);
    const edges = Array.from({ length: 3 }, () => create(slotBytes, STORAGE | COPY_SRC));
    const passes = new RowPasses(device, n, create(PARAMS_BYTES, UNIFORM | COPY_DST), data);
    yield* passes.run(
      pipelines.strengths,
      [
        [1, ids],
        [2, distances],
        [3, strength],
        [4, counters],
      ],
      // Up to 64 bisection steps over the row.
      k * 64
    );
    yield* passes.run(
      pipelines.combine,
      [
        [1, ids],
        [3, strength],
        [4, counters],
        [5, edges[0]],
        [6, edges[1]],
        [7, edges[2]],
      ],
      k * k
    );
    const read = create(stats.byteLength, MAP_READ | COPY_DST);
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(counters, 0, read, 0, stats.byteLength);
    device.queue.submit([encoder.finish()]);
    yield read.mapAsync(GPUMapMode.READ);
    stats.set(new Uint32Array(read.getMappedRange()));
    read.unmap();
    return edges;
  }
}
