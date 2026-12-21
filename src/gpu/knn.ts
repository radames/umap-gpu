/**
 * Exact k-nearest neighbors on WebGPU (`shaders/knn.wgsl`).
 *
 * Same output convention as `fallback/cpu-knn.ts`, except that the distances
 * are accumulated in float32: row `i` is `[i * k, (i + 1) * k)`, self first
 * at distance 0 when the queries are the training rows, the others sorted by
 * (distance, index).
 *
 * @internal
 */
import { runGpuBatches } from './batches.js';
import { getKnnPipeline } from './device.js';
import type { KnnKernel } from '../metric.js';

/** Row-major input and its padded GPU stride in vec4s. @internal */
export interface PackedRows {
  data: Float32Array;
  n: number;
  dim: number;
  dim4: number;
}

/** k-NN lists, row-major `nQueries × k`. @internal */
export interface GpuKnnResult {
  indices: Uint32Array;
  /** Squared Euclidean distances, or Manhattan distances (see `GpuKnnOptions.kernel`). */
  dists: Float32Array;
}

/** Plan the zero-padding to a multiple of 16 floats, applied during upload. @internal */
export function packRows(data: Float32Array, n: number, dim: number): PackedRows {
  return { data, n, dim, dim4: Math.ceil(dim / 16) * 4 };
}

/** @internal */
export interface GpuKnnOptions {
  /** Distance summed over the coordinates (default: `'sqeuclidean'`). */
  kernel?: KnnKernel;
  /**
   * Upper bound on `queries · trainRows · dim4` per submitted dispatch, so
   * that no single command buffer runs long enough to trip a GPU watchdog.
   */
  workPerDispatch?: number;
  /**
   * Training rows scanned per dispatch. Small enough tiles stay in the GPU's
   * caches while all queries scan them. Default: about 1 MiB of rows.
   */
  tileRows?: number;
  /** Optional tighter limit for streaming on low-memory devices. */
  bufferBytes?: number;
  /** Checked at readbacks and when draining the queue in a large search. */
  signal?: AbortSignal;
}

const MiB = 1 << 20;
// Keep a bounded amount of work in flight, including temporary staging copies
// from writeBuffer. A smaller search needs no queue wait before readback.
const MAX_QUEUED_WORK = 32e9;
const MAX_QUEUED_UPLOAD = 128 * MiB;
const WORKGROUP_SIZE = 64;

/**
 * Exact k-NN of `queries` (default: the training rows themselves, each with
 * itself at column 0) among `train`. Requires `1 <= k <= train.n`.
 *
 * Streams matrices in batches, requiring only a single input and result
 * row to fit the device buffer size limits. Rejects if the
 * device reports a validation or out-of-memory error, or is lost before the
 * result is read back. Every buffer it creates is destroyed before it
 * returns.
 *
 * @internal
 */
export async function gpuKnn(
  device: GPUDevice,
  train: PackedRows,
  k: number,
  queries: PackedRows | null = null,
  opts: GpuKnnOptions = {}
): Promise<GpuKnnResult> {
  const selfFirst = queries === null;
  const q = queries ?? train;
  if (q.dim !== train.dim || q.dim4 !== train.dim4) throw new Error('gpuKnn: dimension mismatch');
  if (!Number.isInteger(k) || k < 1 || k > train.n) {
    throw new Error(`gpuKnn: k must be an integer in [1, ${train.n}], got ${k}`);
  }
  const rowBytes = train.dim4 * 16;
  const limit = Math.min(
    device.limits.maxStorageBufferBindingSize,
    device.limits.maxBufferSize,
    opts.bufferBytes ?? Infinity
  );
  const largest = Math.max(rowBytes, k * 4);
  if (largest > limit) {
    throw new Error(
      `gpuKnn: a ${largest}-byte row exceeds the device's storage buffer limit (${limit} bytes)`
    );
  }
  // At most two 64 MiB input buffers, plus two 16 MiB results and their
  // readback buffers. Allow a single wider row when the device supports it.
  const inputRows = Math.max(1, Math.floor(Math.min(limit, 64 * MiB) / rowBytes));
  const outputRows = Math.max(1, Math.floor(Math.min(limit, 16 * MiB) / (k * 4)));
  const trainRows = Math.min(train.n, inputRows);
  const queryRows = Math.min(q.n, inputRows, outputRows);
  const shared = selfFirst && queryRows === train.n;
  opts.signal?.throwIfAborted();
  const pipeline = await getKnnPipeline(device, opts.kernel ?? 'sqeuclidean');
  const indices = new Uint32Array(q.n * k);
  const dists = new Float32Array(q.n * k);
  const owned: GPUBuffer[] = [];

  try {
    await runGpuBatches(device, batches(), opts.signal);
    return { indices, dists };
  } finally {
    for (const b of owned) b.destroy();
  }

  function* batches(): Generator<Promise<unknown>, void> {
    const create = (size: number, usage: GPUBufferUsageFlags) => {
      const buf = device.createBuffer({ size: Math.max(16, size), usage });
      owned.push(buf);
      return buf;
    };
    const input = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const output = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
    const readback = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
    const outBytes = queryRows * k * 4;
    const trainBuf = create(trainRows * rowBytes, input);
    const queryBuf = shared ? trainBuf : create(queryRows * rowBytes, input);
    const idxBuf = create(outBytes, output);
    const distBuf = create(outBytes, output);
    const idxRead = create(outBytes, readback);
    const distRead = create(outBytes, readback);
    const uniform = create(48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: { buffer: trainBuf } },
        { binding: 2, resource: { buffer: queryBuf } },
        { binding: 3, resource: { buffer: idxBuf } },
        { binding: 4, resource: { buffer: distBuf } },
      ],
    });

    const tileRows = Math.max(1, opts.tileRows ?? Math.ceil(MiB / rowBytes));
    const budget = opts.workPerDispatch ?? 2e9;
    const maxRows = device.limits.maxComputeWorkgroupsPerDimension * WORKGROUP_SIZE;
    const params = new Uint32Array(9);
    // A single scratch block handles unaligned data. Both input sets have
    // the same dimension, so the trailing zeros never need to be rewritten.
    const stride = rowBytes / 4;
    const scratchRows = Math.min(
      Math.max(trainRows, queryRows),
      Math.max(1, Math.floor((4 * MiB) / rowBytes))
    );
    const scratch = train.dim === stride ? null : new Float32Array(scratchRows * stride);
    const upload = (buf: GPUBuffer, rows: PackedRows, start: number, count: number) => {
      if (!scratch) {
        device.queue.writeBuffer(
          buf,
          0,
          rows.data as Float32Array<ArrayBuffer>,
          start * stride,
          count * stride
        );
        return;
      }
      for (let offset = 0; offset < count; offset += scratchRows) {
        const take = Math.min(scratchRows, count - offset);
        for (let i = 0; i < take; i++) {
          const src = (start + offset + i) * rows.dim;
          scratch.set(rows.data.subarray(src, src + rows.dim), i * stride);
        }
        device.queue.writeBuffer(buf, offset * rowBytes, scratch, 0, take * stride);
      }
    };

    for (let queryOffset = 0; queryOffset < q.n; queryOffset += queryRows) {
      const queryCount = Math.min(queryRows, q.n - queryOffset);
      if (!shared) upload(queryBuf, q, queryOffset, queryCount);
      let uploaded = shared ? 0 : queryCount * rowBytes;
      let work = 0;
      // Visit training rows in ascending order across uploads and tiles to
      // preserve the shader's index tie-break. A resident matrix uploads once.
      for (let trainOffset = 0; trainOffset < train.n; trainOffset += trainRows) {
        const trainCount = Math.min(trainRows, train.n - trainOffset);
        if (queryOffset === 0 || trainRows < train.n) {
          if (uploaded + trainCount * rowBytes > MAX_QUEUED_UPLOAD) {
            yield device.queue.onSubmittedWorkDone();
            work = uploaded = 0;
          }
          upload(trainBuf, train, trainOffset, trainCount);
          uploaded += trainCount * rowBytes;
        }
        for (let start = 0; start < trainCount; start += tileRows) {
          const end = Math.min(trainCount, start + tileRows);
          const perRow = (end - start) * train.dim4;
          const rowsPerDispatch = Math.min(
            maxRows,
            Math.max(WORKGROUP_SIZE, Math.floor(budget / perRow / WORKGROUP_SIZE) * WORKGROUP_SIZE)
          );
          for (let offset = 0; offset < queryCount; offset += rowsPerDispatch) {
            const rows = Math.min(rowsPerDispatch, queryCount - offset);
            if (work >= MAX_QUEUED_WORK) {
              yield device.queue.onSubmittedWorkDone();
              work = uploaded = 0;
            }
            params.set([
              queryCount,
              train.dim4 / 4,
              k,
              offset,
              selfFirst ? 1 : 0,
              start,
              end,
              trainOffset,
              queryOffset,
            ]);
            device.queue.writeBuffer(uniform, 0, params);
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, bindGroup);
            pass.dispatchWorkgroups(Math.ceil(rows / WORKGROUP_SIZE));
            pass.end();
            device.queue.submit([encoder.finish()]);
            work += rows * perRow;
          }
        }
      }

      const bytes = queryCount * k * 4;
      const copy = device.createCommandEncoder();
      copy.copyBufferToBuffer(idxBuf, 0, idxRead, 0, bytes);
      copy.copyBufferToBuffer(distBuf, 0, distRead, 0, bytes);
      device.queue.submit([copy.finish()]);
      yield Promise.all([
        idxRead.mapAsync(GPUMapMode.READ, 0, bytes),
        distRead.mapAsync(GPUMapMode.READ, 0, bytes),
      ]);
      indices.set(new Uint32Array(idxRead.getMappedRange(0, bytes)), queryOffset * k);
      dists.set(new Float32Array(distRead.getMappedRange(0, bytes)), queryOffset * k);
      idxRead.unmap();
      distRead.unmap();
    }
  }
}
