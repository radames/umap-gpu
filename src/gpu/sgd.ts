/// <reference types="@webgpu/types" />

import { getGPUDevice, getSgdPipelines } from './device.js';
import type { SgdPipelines } from './device.js';
import type { GpuEdges } from './fuzzy-graph.js';

import { alphaSchedule } from '../fallback/cpu-sgd.js';

export interface SGDParams {
  a: number;
  b: number;
  /** Repulsion weight (umap-learn `repulsion_strength`). */
  gamma: number;
  /** Negative samples per positive sample (umap-learn `negative_sample_rate`). */
  negativeSampleRate: number;
  /** Initial learning rate (umap-learn `learning_rate`). Default 1. */
  learningRate?: number;
}

/**
 * Most epochs `GPUSgdRun.runEpochs()` submits before it waits for the GPU to
 * catch up. Bounding the backlog limits the latency of readback and abort.
 *
 * @internal
 */
export const MAX_UNAWAITED_EPOCHS = 50;

// Fit requests 10 epochs at a time. Cap the work per submission for large
// graphs, so batching doesn't turn one command buffer into a long GPU task.
const MAX_BATCH_EPOCHS = 10;
// Allow a full batch for up to 2M edges with 2 components and 5 negatives.
const MAX_BATCH_WORK = 240_000_000;
const WORKGROUP_SIZE = 256;

/** Cover a linear array with a nearly rectangular grid, including past the
 * usual 65,535 workgroup (16,776,960 element) limit along X. @internal */
export function sgdDispatchSize(length: number, limit: number): [number, number] {
  const groups = Math.ceil(length / WORKGROUP_SIZE);
  const y = Math.max(1, Math.ceil(groups / limit));
  if (y > limit) throw new Error('GPU SGD exceeds the device workgroup limit');
  return [Math.ceil(groups / y), y];
}

/** Hash of the directed edge (i, j) with period bits `w` (murmur3's finalizer). */
function hashEdge(i: number, j: number, w: number): number {
  let h = Math.imul(i ^ w, 0x85ebca6b) ^ j;
  h = Math.imul(h ^ (h >>> 15), 0xc2b2ae35);
  return h ^ (h >>> 13);
}

/**
 * Whether the edges pair up as (i, j) and (j, i) with the same float32 sampling
 * period (`periodBits`, the bits of `epochs_per_sample`), so that both
 * directions always fire in the same epoch. The edge order does not matter.
 *
 * Compares sums of hashes over the edges and over their reverses, which avoids
 * the random reads of an exact lookup. A symmetric graph is always recognized;
 * any other passes with a probability of about 2^-32.
 *
 * @internal
 */
export function isSymmetricGraph(
  head: Uint32Array,
  tail: Uint32Array,
  periodBits: Uint32Array
): boolean {
  let a = 0;
  let b = 0;
  for (let e = 0; e < head.length; e++) {
    const x = hashEdge(head[e], tail[e], periodBits[e]);
    const y = hashEdge(tail[e], head[e], periodBits[e]);
    a = (a + x - y) | 0;
    b = (b + Math.imul(x ^ (x >>> 16), 0x9e3779b1) - Math.imul(y ^ (y >>> 16), 0x9e3779b1)) | 0;
  }
  return a === 0 && b === 0;
}

/**
 * GPU-accelerated SGD optimizer for UMAP embedding.
 *
 * Uses umap-learn's sampling schedule (epochs_per_sample,
 * epoch_of_next_negative_sample), learning-rate schedule, gradients and
 * clipping. Unlike umap-learn, which updates positions sequentially edge by
 * edge, all steps of an epoch are computed from the positions at the start of
 * the epoch and then summed (a Jacobi-style update).
 *
 * Two dispatches per epoch eliminate write-write races on shared positions.
 *   Pass 1 (sgd.wgsl):           Each thread accumulates its attraction and
 *                                  repulsion gradients into an atomic<i32>
 *                                  forces buffer — no direct embedding writes.
 *   Pass 2 (apply-forces.wgsl):  Each thread applies one element's accumulated
 *                                  force to the embedding and resets the
 *                                  accumulator to zero for the next epoch.
 *
 * Pass 1 skips the scatter onto each edge's tail when the graph is symmetric
 * (see sgd.wgsl), which `begin()` checks unless its caller knows it.
 *
 * One command encoder batches up to 10 epochs in a single compute pass.
 *
 * A run is split into `begin()` (upload) → `GPUSgdRun.runEpochs()` (any
 * number of times) → `GPUSgdRun.read()` → `GPUSgdRun.end()` (release), so a
 * caller can advance the layout a few epochs at a time. `optimize()` does all
 * of it in one call.
 *
 * @internal
 */
export class GPUSgd {
  private device!: GPUDevice;

  /** Acquire the shared device. */
  async init(): Promise<void> {
    // Use the shared cached device (handles device.lost and avoids exhausting
    // the browser's device limit on repeated fit() calls).
    const device = await getGPUDevice();
    if (!device) throw new Error('WebGPU not supported');
    this.device = device;
  }

  /**
   * Upload the embedding, graph and sampling schedule and return a run that
   * is ready for its first epoch. Draws one per-edge seed from `rng` per edge,
   * so a seeded `rng` makes the whole run reproducible bit for bit, however
   * its epochs are split across `runEpochs()` calls. The first run on a device
   * for a given `nComponents` compiles its pipelines (see `getSgdPipelines`).
   *
   * @param embedding   - Initial embedding positions [nVertices * nComponents]
   * @param head        - Edge source node indices
   * @param tail        - Edge target node indices
   * @param epochsPerSample - Per-edge epoch sampling period
   * @param nVertices   - Number of data points
   * @param nComponents - Embedding dimensionality (typically 2)
   * @param nEpochs     - Total number of optimization epochs
   * @param params      - UMAP curve parameters and repulsion settings
   * @param edges       - Symmetric edges already on this device, with their
   *   schedule and seeds. They replace `head`, `tail` and `epochsPerSample`, and
   *   nothing is drawn from `rng`. The run destroys `edges.owned`.
   * @param knownSymmetric - The graph passes `isSymmetricGraph`: skip that check
   */
  async begin(
    embedding: Float32Array,
    head: Uint32Array,
    tail: Uint32Array,
    epochsPerSample: ArrayLike<number>,
    nVertices: number,
    nComponents: number,
    nEpochs: number,
    params: SGDParams,
    rng: () => number = Math.random,
    edges?: GpuEdges,
    knownSymmetric = false
  ): Promise<GPUSgdRun> {
    if (!this.device) throw new Error('GPUSgd.begin(): call init() first');
    const device = this.device;
    const pipelines = await getSgdPipelines(device, nComponents);
    // Allocation errors can be asynchronous. Pop both scopes before yielding
    // so concurrent runs sharing this device never intercept each other's errors.
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let run: GPUSgdRun | undefined;
    try {
      try {
        run = new GPUSgdRun(
          device,
          pipelines,
          embedding,
          head,
          tail,
          epochsPerSample,
          nVertices,
          nComponents,
          nEpochs,
          params,
          rng,
          edges,
          knownSymmetric
        );
      } finally {
        const [validation, oom] = await Promise.all([
          device.popErrorScope(),
          device.popErrorScope(),
        ]);
        const error = oom ?? validation;
        if (error) throw new Error('GPU SGD: ' + error.message);
      }
      return run;
    } catch (err) {
      run?.end();
      throw err;
    }
  }

  /**
   * Run all `nEpochs` of SGD on the GPU and return the optimized embedding.
   * Calls `onProgress(epoch, nEpochs)` after each chunk (every
   * 10 epochs and after the last one). GPU buffers are released when it
   * returns or throws.
   */
  async optimize(
    embedding: Float32Array,
    head: Uint32Array,
    tail: Uint32Array,
    epochsPerSample: ArrayLike<number>,
    nVertices: number,
    nComponents: number,
    nEpochs: number,
    params: SGDParams,
    onProgress?: (epoch: number, nEpochs: number) => void,
    rng: () => number = Math.random
  ): Promise<Float32Array> {
    const run = await this.begin(
      embedding,
      head,
      tail,
      epochsPerSample,
      nVertices,
      nComponents,
      nEpochs,
      params,
      rng
    );
    try {
      while (run.epoch < nEpochs) {
        await run.runEpochs(10);
        onProgress?.(run.epoch - 1, nEpochs);
      }
      return await run.read();
    } finally {
      run.end();
    }
  }
}

/**
 * One in-progress GPU optimization: the uploaded buffers plus the epoch
 * counter. Obtain it from `GPUSgd.begin()`; always call `end()` when done
 * (also after an error or abort) to release the GPU buffers.
 *
 * @internal
 */
export class GPUSgdRun {
  /** Number of epochs submitted so far. */
  epoch = 0;
  /** Epochs submitted since the last wait for the GPU. */
  private unawaited = 0;
  private ended = false;
  private readonly buffers: GPUBuffer[] = [];
  private readonly embeddingBuf: GPUBuffer;
  private readonly paramsBuf: GPUBuffer;
  private readonly paramsData: Uint32Array<ArrayBuffer>;
  private readonly paramsFloat: Float32Array;
  private readonly stride: number;
  private readonly sgdGroups: GPUBindGroup[] = [];
  private readonly applyGroups: GPUBindGroup[] = [];
  private readonly sgdGrid: [number, number];
  private readonly applyGrid: [number, number];
  private readonly alphas: Float64Array;
  private readonly byteLength: number;
  private readBuf: GPUBuffer | null = null;

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: SgdPipelines,
    embedding: Float32Array,
    head: Uint32Array,
    tail: Uint32Array,
    epochsPerSample: ArrayLike<number>,
    nVertices: number,
    nComponents: number,
    readonly nEpochs: number,
    params: SGDParams,
    rng: () => number,
    edges?: GpuEdges,
    knownSymmetric = false
  ) {
    const nEdges = edges?.count ?? head.length;
    this.byteLength = embedding.byteLength;
    const largest = Math.max(nEdges * 4, this.byteLength);
    const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
    if (largest > limit) {
      throw new Error(
        `GPU SGD: a ${largest}-byte buffer exceeds the device's storage buffer limit (${limit} bytes)`
      );
    }
    const maxGroups = device.limits.maxComputeWorkgroupsPerDimension;
    this.sgdGrid = sgdDispatchSize(nEdges, maxGroups);
    this.applyGrid = sgdDispatchSize(embedding.length, maxGroups);
    this.alphas = alphaSchedule(params.learningRate ?? 1.0, nEpochs);

    try {
      // --- SGD pass buffers ---
      this.embeddingBuf = this.makeBuffer(
        embedding,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
      );
      const source =
        edges ?? this.uploadEdges(head, tail, epochsPerSample, params, rng, knownSymmetric);
      if (edges) this.buffers.push(...edges.owned);
      const symmetric = source.symmetric ? 1 : 0;

      // WebGPU buffers start zeroed.
      const forcesBuf = this.track(
        device.createBuffer({ size: this.byteLength, usage: GPUBufferUsage.STORAGE })
      );

      // One aligned uniform slot per epoch, shared by both passes. Offsets
      // stay fixed, so 'auto' pipeline layouts and bind groups can be reused.
      const work = nEdges * nComponents * (1 + params.negativeSampleRate);
      const slots = Math.max(
        1,
        Math.min(nEpochs, MAX_BATCH_EPOCHS, Math.floor(MAX_BATCH_WORK / work))
      );
      const align = device.limits.minUniformBufferOffsetAlignment;
      const size = 40; // Params: 4 u32 + 5 f32 + 1 u32
      this.stride = (Math.ceil(size / align) * align) / 4;
      this.paramsData = new Uint32Array(slots * this.stride);
      this.paramsFloat = new Float32Array(this.paramsData.buffer);
      this.paramsBuf = this.track(
        device.createBuffer({
          size: this.paramsData.byteLength,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        })
      );
      const sgdLayout = pipelines.sgd.getBindGroupLayout(0);
      const applyLayout = pipelines.applyForces.getBindGroupLayout(0);
      for (let slot = 0; slot < slots; slot++) {
        const word = slot * this.stride;
        this.paramsData.set([nEdges, nVertices, nComponents], word);
        this.paramsFloat.set(
          [params.a, params.b, params.gamma, params.negativeSampleRate],
          word + 4
        );
        this.paramsData[word + 9] = symmetric;
        const uniform = { buffer: this.paramsBuf, offset: word * 4, size };
        this.sgdGroups.push(
          device.createBindGroup({
            layout: sgdLayout,
            entries: [
              { binding: 0, resource: { buffer: source.period } },
              { binding: 1, resource: { buffer: source.head } },
              { binding: 2, resource: { buffer: source.tail } },
              { binding: 3, resource: { buffer: this.embeddingBuf } },
              { binding: 4, resource: { buffer: source.next } },
              { binding: 5, resource: uniform },
              { binding: 6, resource: { buffer: source.seeds } },
              { binding: 7, resource: { buffer: forcesBuf } },
              { binding: 8, resource: { buffer: source.nextNegative } },
            ],
          })
        );
        this.applyGroups.push(
          device.createBindGroup({
            layout: applyLayout,
            entries: [
              { binding: 0, resource: { buffer: this.embeddingBuf } },
              { binding: 1, resource: { buffer: forcesBuf } },
              { binding: 2, resource: uniform },
            ],
          })
        );
      }
    } catch (err) {
      this.end();
      throw err;
    }
  }

  /** True once `end()` has released the buffers. */
  get isEnded(): boolean {
    return this.ended;
  }

  /**
   * Submit up to `count` more epochs (never past `nEpochs`). Does not wait for
   * the GPU to finish them: `read()` does, and some browsers take ~100 ms to
   * resolve `onSubmittedWorkDone` whatever the workload, which would cap a
   * step-per-frame loop at a few frames per second. To keep the backlog
   * bounded it waits once every `MAX_UNAWAITED_EPOCHS` submitted epochs,
   * counted across calls. Returns the number of epochs submitted.
   */
  async runEpochs(count: number): Promise<number> {
    this.assertLive();
    const { device } = this;
    const start = this.epoch;
    const end = Math.min(this.nEpochs, start + Math.max(0, Math.floor(count)));
    let epoch = start;
    while (epoch < end) {
      this.assertLive();
      const batch = Math.min(
        this.sgdGroups.length,
        end - epoch,
        MAX_UNAWAITED_EPOCHS - this.unawaited
      );
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (let slot = 0; slot < batch; slot++, epoch++) {
        const word = slot * this.stride;
        this.paramsData[word + 3] = epoch;
        this.paramsFloat[word + 8] = this.alphas[epoch];

        // Every compute dispatch is a separate usage scope. The next one
        // sees the preceding writes, even inside the same compute pass.
        pass.setPipeline(this.pipelines.sgd);
        pass.setBindGroup(0, this.sgdGroups[slot]);
        pass.dispatchWorkgroups(...this.sgdGrid);
        pass.setPipeline(this.pipelines.applyForces);
        pass.setBindGroup(0, this.applyGroups[slot]);
        pass.dispatchWorkgroups(...this.applyGrid);
      }
      pass.end();
      device.queue.writeBuffer(this.paramsBuf, 0, this.paramsData, 0, batch * this.stride);
      device.queue.submit([encoder.finish()]);

      this.unawaited += batch;
      if (this.unawaited >= MAX_UNAWAITED_EPOCHS) {
        this.unawaited = 0;
        await device.queue.onSubmittedWorkDone();
      }
    }
    this.assertLive();
    this.epoch = end;
    return end - start;
  }

  /**
   * Copy the current embedding back to the CPU. This is a GPU→CPU readback
   * (a copy plus `mapAsync`), so it costs a round trip: call it when the
   * positions are needed (e.g. once per animation frame), not every epoch.
   */
  async read(): Promise<Float32Array> {
    this.assertLive();
    if (!this.readBuf) {
      this.readBuf = this.track(
        this.device.createBuffer({
          size: this.byteLength,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        })
      );
    }
    const readBuf = this.readBuf;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.embeddingBuf, 0, readBuf, 0, this.byteLength);
    this.device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    this.unawaited = 0; // the map resolves after everything submitted before it
    const result = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();
    return result;
  }

  /** Release every GPU buffer of the run. Safe to call more than once. */
  end(): void {
    if (this.ended) return;
    this.ended = true;
    for (const buf of this.buffers) buf.destroy();
    this.buffers.length = 0;
    this.readBuf = null;
  }

  private uploadEdges(
    head: Uint32Array,
    tail: Uint32Array,
    epochsPerSample: ArrayLike<number>,
    params: SGDParams,
    rng: () => number,
    knownSymmetric: boolean
  ): Omit<GpuEdges, 'count' | 'owned'> {
    const nEdges = head.length;
    const headBuf = this.makeBuffer(head, GPUBufferUsage.STORAGE);
    const tailBuf = this.makeBuffer(tail, GPUBufferUsage.STORAGE);
    // Fill the mapped buffers directly, avoiding three edge-sized CPU
    // temporaries. Round the period to f32 before dividing, as in the shader.
    const period = this.mappedStorage(nEdges);
    const epsRange = period.getMappedRange();
    const eps = new Float32Array(epsRange);
    eps.set(epochsPerSample);
    const symmetric = knownSymmetric || isSymmetricGraph(head, tail, new Uint32Array(epsRange));
    const next = this.makeBuffer(eps, GPUBufferUsage.STORAGE);
    const nextNegative = this.mappedStorage(nEdges);
    const nextNeg = new Float32Array(nextNegative.getMappedRange());
    if (params.negativeSampleRate > 0) {
      for (let i = 0; i < nEdges; i++) nextNeg[i] = eps[i] / params.negativeSampleRate;
    }
    nextNegative.unmap();
    period.unmap();

    const seeds = this.mappedStorage(nEdges);
    const values = new Uint32Array(seeds.getMappedRange());
    for (let i = 0; i < nEdges; i++) values[i] = (rng() * 0xffffffff) | 0;
    seeds.unmap();
    return { head: headBuf, tail: tailBuf, period, next, nextNegative, seeds, symmetric };
  }

  private assertLive(): void {
    if (this.ended) throw new Error('GPU SGD run has ended; its buffers were released');
  }

  private track(buf: GPUBuffer): GPUBuffer {
    this.buffers.push(buf);
    return buf;
  }

  private mappedStorage(
    length: number,
    usage: GPUBufferUsageFlags = GPUBufferUsage.STORAGE
  ): GPUBuffer {
    return this.track(
      this.device.createBuffer({
        size: length * 4,
        usage,
        mappedAtCreation: true,
      })
    );
  }

  private makeBuffer(data: Float32Array | Uint32Array, usage: number): GPUBuffer {
    const buf = this.mappedStorage(data.length, usage);
    if (data instanceof Float32Array) {
      new Float32Array(buf.getMappedRange()).set(data);
    } else {
      new Uint32Array(buf.getMappedRange()).set(data);
    }
    buf.unmap();
    return buf;
  }
}
