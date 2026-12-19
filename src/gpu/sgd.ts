/// <reference types="@webgpu/types" />

import { getGPUDevice, getSgdPipelines } from './device.js';
import type { SgdPipelines } from './device.js';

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
 * catch up. Every epoch is one queue submission; bounding the backlog keeps
 * the queue (and the latency of a later readback or abort) short in long runs.
 *
 * @internal
 */
export const MAX_UNAWAITED_EPOCHS = 50;

/**
 * GPU-accelerated SGD optimizer for UMAP embedding.
 *
 * Uses umap-learn's sampling schedule (epochs_per_sample,
 * epoch_of_next_negative_sample), learning-rate schedule, gradients and
 * clipping. Unlike umap-learn, which updates positions sequentially edge by
 * edge, all steps of an epoch are computed from the positions at the start of
 * the epoch and then summed (a Jacobi-style update).
 *
 * Uses a two-pass design per epoch to eliminate write-write races on shared
 * vertex positions:
 *   Pass 1 (sgd.wgsl):           Each thread accumulates its attraction and
 *                                  repulsion gradients into an atomic<i32>
 *                                  forces buffer — no direct embedding writes.
 *   Pass 2 (apply-forces.wgsl):  Each thread applies one element's accumulated
 *                                  force to the embedding and resets the
 *                                  accumulator to zero for the next epoch.
 *
 * Both passes are submitted in the same command encoder so WebGPU guarantees
 * sequential execution and storage-buffer visibility between them.
 *
 * A run is split into `begin()` (upload) → `GPUSgdRun.runEpochs()` (any
 * number of times) → `GPUSgdRun.read()` → `GPUSgdRun.end()` (release), so a
 * caller can advance the layout a few epochs at a time. `optimize()` does all
 * of it in one call.
 */
export class GPUSgd {
  private device!: GPUDevice;
  private pipelines!: SgdPipelines;

  /**
   * Acquire the shared device and its compute pipelines. Pipelines are
   * compiled once per device (see `getSgdPipelines`), so this is cheap after
   * the first call.
   */
  async init(): Promise<void> {
    // Use the shared cached device (handles device.lost and avoids exhausting
    // the browser's device limit on repeated fit() calls).
    const device = await getGPUDevice();
    if (!device) throw new Error('WebGPU not supported');
    this.device = device;
    this.pipelines = await getSgdPipelines(device);
  }

  /**
   * Upload the embedding, graph and sampling schedule and return a run that
   * is ready for its first epoch. Draws one per-edge seed from `rng` per edge,
   * so a seeded `rng` makes the whole run reproducible bit for bit, however
   * its epochs are split across `runEpochs()` calls.
   *
   * @param embedding   - Initial embedding positions [nVertices * nComponents]
   * @param head        - Edge source node indices
   * @param tail        - Edge target node indices
   * @param epochsPerSample - Per-edge epoch sampling period
   * @param nVertices   - Number of data points
   * @param nComponents - Embedding dimensionality (typically 2)
   * @param nEpochs     - Total number of optimization epochs
   * @param params      - UMAP curve parameters and repulsion settings
   */
  begin(
    embedding: Float32Array,
    head: Uint32Array,
    tail: Uint32Array,
    epochsPerSample: ArrayLike<number>,
    nVertices: number,
    nComponents: number,
    nEpochs: number,
    params: SGDParams,
    rng: () => number = Math.random
  ): GPUSgdRun {
    if (!this.device) throw new Error('GPUSgd.begin(): call init() first');
    return new GPUSgdRun(
      this.device,
      this.pipelines,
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
  }

  /**
   * Run all `nEpochs` of SGD on the GPU and return the optimized embedding.
   * Calls `onProgress(epoch, nEpochs)` after each synchronisation point (every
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
    const run = this.begin(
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
  /** Number of epochs submitted and completed so far. */
  epoch = 0;
  /** Epochs submitted since the last wait for the GPU. */
  private unawaited = 0;
  private ended = false;
  private readonly buffers: GPUBuffer[] = [];
  private readonly embeddingBuf: GPUBuffer;
  private readonly sgdParamsBuf: GPUBuffer;
  private readonly applyParamsBuf: GPUBuffer;
  private readonly sgdBindGroup: GPUBindGroup;
  private readonly applyBindGroup: GPUBindGroup;
  private readonly alphas: Float64Array;
  private readonly nEdges: number;
  private readonly nEmbeddingElements: number;
  private readonly byteLength: number;
  private readBuf: GPUBuffer | null = null;

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: SgdPipelines,
    embedding: Float32Array,
    head: Uint32Array,
    tail: Uint32Array,
    epochsPerSample: ArrayLike<number>,
    private readonly nVertices: number,
    private readonly nComponents: number,
    readonly nEpochs: number,
    private readonly params: SGDParams,
    rng: () => number
  ) {
    const nEdges = head.length;
    this.nEdges = nEdges;
    this.nEmbeddingElements = nVertices * nComponents;
    this.byteLength = embedding.byteLength;

    try {
      // --- SGD pass buffers ---
      this.embeddingBuf = this.makeBuffer(
        embedding,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
      );
      const headBuf = this.makeBuffer(head, GPUBufferUsage.STORAGE);
      const tailBuf = this.makeBuffer(tail, GPUBufferUsage.STORAGE);
      const eps32 = Float32Array.from(epochsPerSample);
      const epsBuf = this.makeBuffer(eps32, GPUBufferUsage.STORAGE);

      // umap-learn: epoch_of_next_sample = epochs_per_sample.copy() and
      // epoch_of_next_negative_sample = epochs_per_sample / negative_sample_rate.
      const epochNextBuf = this.makeBuffer(eps32, GPUBufferUsage.STORAGE);
      const epochNextNeg = eps32.map((v) => v / params.negativeSampleRate);
      const epochNextNegBuf = this.makeBuffer(epochNextNeg, GPUBufferUsage.STORAGE);
      this.alphas = alphaSchedule(params.learningRate ?? 1.0, nEpochs);

      const seeds = new Uint32Array(nEdges);
      for (let i = 0; i < nEdges; i++) {
        seeds[i] = (rng() * 0xffffffff) | 0;
      }
      const seedsBuf = this.makeBuffer(seeds, GPUBufferUsage.STORAGE);

      // Forces buffer: atomic<i32> accumulator, zero-initialized.
      // Shared between the SGD pass (writes) and the apply-forces pass (reads+resets).
      const forcesBuf = this.track(
        device.createBuffer({
          size: this.nEmbeddingElements * 4,
          usage: GPUBufferUsage.STORAGE,
          mappedAtCreation: true,
        })
      );
      new Int32Array(forcesBuf.getMappedRange()).fill(0);
      forcesBuf.unmap();

      // SGD params uniform buffer: 4×u32 + 4×f32 = 32 bytes
      this.sgdParamsBuf = this.track(
        device.createBuffer({
          size: 32,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        })
      );

      // Apply-forces params uniform buffer: u32 + f32 = 8 bytes (padded to 16 for alignment)
      this.applyParamsBuf = this.track(
        device.createBuffer({
          size: 16,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        })
      );

      // Bind groups are created once per run: they capture buffer references,
      // not contents, so later writeBuffer() updates of the uniforms are seen
      // by every dispatch.
      this.sgdBindGroup = device.createBindGroup({
        layout: pipelines.sgd.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: epsBuf } },
          { binding: 1, resource: { buffer: headBuf } },
          { binding: 2, resource: { buffer: tailBuf } },
          { binding: 3, resource: { buffer: this.embeddingBuf } },
          { binding: 4, resource: { buffer: epochNextBuf } },
          { binding: 5, resource: { buffer: this.sgdParamsBuf } },
          { binding: 6, resource: { buffer: seedsBuf } },
          { binding: 7, resource: { buffer: forcesBuf } },
          { binding: 8, resource: { buffer: epochNextNegBuf } },
        ],
      });

      this.applyBindGroup = device.createBindGroup({
        layout: pipelines.applyForces.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.embeddingBuf } },
          { binding: 1, resource: { buffer: forcesBuf } },
          { binding: 2, resource: { buffer: this.applyParamsBuf } },
        ],
      });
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
    const sgdParamsData = new ArrayBuffer(32);
    const u32View = new Uint32Array(sgdParamsData);
    const f32View = new Float32Array(sgdParamsData);
    const applyParamsData = new ArrayBuffer(16);
    const applyU32 = new Uint32Array(applyParamsData);
    const applyF32 = new Float32Array(applyParamsData);

    for (let epoch = start; epoch < end; epoch++) {
      this.assertLive();
      // Write SGD params uniform
      u32View[0] = this.nEdges;
      u32View[1] = this.nVertices;
      u32View[2] = this.nComponents;
      u32View[3] = epoch;
      f32View[4] = this.params.a;
      f32View[5] = this.params.b;
      f32View[6] = this.params.gamma;
      f32View[7] = this.params.negativeSampleRate;
      device.queue.writeBuffer(this.sgdParamsBuf, 0, sgdParamsData);

      // Write apply-forces params uniform
      applyU32[0] = this.nEmbeddingElements;
      applyF32[1] = this.alphas[epoch];
      device.queue.writeBuffer(this.applyParamsBuf, 0, applyParamsData);

      // Submit both passes in one encoder: WebGPU guarantees sequential execution
      // and storage-buffer visibility between compute passes within the same submit.
      const encoder = device.createCommandEncoder();

      const sgdPass = encoder.beginComputePass();
      sgdPass.setPipeline(this.pipelines.sgd);
      sgdPass.setBindGroup(0, this.sgdBindGroup);
      sgdPass.dispatchWorkgroups(Math.ceil(this.nEdges / 256));
      sgdPass.end();

      const applyPass = encoder.beginComputePass();
      applyPass.setPipeline(this.pipelines.applyForces);
      applyPass.setBindGroup(0, this.applyBindGroup);
      applyPass.dispatchWorkgroups(Math.ceil(this.nEmbeddingElements / 256));
      applyPass.end();

      device.queue.submit([encoder.finish()]);

      if (++this.unawaited >= MAX_UNAWAITED_EPOCHS) {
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

  private assertLive(): void {
    if (this.ended) throw new Error('GPU SGD run has ended; its buffers were released');
  }

  private track(buf: GPUBuffer): GPUBuffer {
    this.buffers.push(buf);
    return buf;
  }

  private makeBuffer(data: Float32Array | Uint32Array, usage: number): GPUBuffer {
    const buf = this.track(
      this.device.createBuffer({
        size: data.byteLength,
        usage,
        mappedAtCreation: true,
      })
    );
    if (data instanceof Float32Array) {
      new Float32Array(buf.getMappedRange()).set(data);
    } else {
      new Uint32Array(buf.getMappedRange()).set(data);
    }
    buf.unmap();
    return buf;
  }
}
