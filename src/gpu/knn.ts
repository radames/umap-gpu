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
import { getKnnPipeline } from './device.js';
import type { KnnKernel } from '../metric.js';

/** Row-major matrix of `n` rows zero-padded to `dim4 * 4` floats (a multiple of 16). @internal */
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

/** Pad the `n × dim` row-major matrix `data` to rows of a multiple of 16 floats. @internal */
export function packRows(data: Float32Array, n: number, dim: number): PackedRows {
  const dim4 = Math.ceil(dim / 16) * 4;
  const stride = dim4 * 4;
  if (stride === dim) return { data, n, dim, dim4 };
  const out = new Float32Array(n * stride);
  for (let i = 0; i < n; i++) out.set(data.subarray(i * dim, (i + 1) * dim), i * stride);
  return { data: out, n, dim, dim4 };
}

/**
 * Bytes of the largest buffer `gpuKnn` would create, to compare with the
 * device's `maxStorageBufferBindingSize` and `maxBufferSize`.
 *
 * @internal
 */
export function gpuKnnMaxBufferBytes(nTrain: number, nQueries: number, dim: number, k: number) {
  const rowBytes = Math.ceil(dim / 16) * 64;
  return Math.max(nTrain * rowBytes, nQueries * rowBytes, nQueries * k * 4);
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
}

const FLT_MAX = 3.4028234663852886e38;
const WORKGROUP_SIZE = 64;

/**
 * Exact k-NN of `queries` (default: the training rows themselves, each with
 * itself at column 0) among `train`. Requires `1 <= k <= train.n`.
 *
 * Throws if a buffer would exceed the device's limits, and rejects if the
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
  if (q.dim4 !== train.dim4) throw new Error('gpuKnn: dimension mismatch');
  if (!Number.isInteger(k) || k < 1 || k > train.n) {
    throw new Error(`gpuKnn: k must be an integer in [1, ${train.n}], got ${k}`);
  }
  const largest = gpuKnnMaxBufferBytes(train.n, q.n, train.dim, k);
  const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  if (largest > limit) {
    throw new Error(
      `gpuKnn: a ${largest}-byte buffer exceeds the device's storage buffer limit (${limit} bytes)`
    );
  }

  const pipeline = await getKnnPipeline(device, opts.kernel ?? 'sqeuclidean');

  // Everything from here to the last submit is synchronous, so the error
  // scopes catch only this function's calls.
  const owned: GPUBuffer[] = [];
  const outBytes = q.n * k * 4;
  let readBuffers: [GPUBuffer, GPUBuffer] | null = null;
  let mapped: Promise<unknown> | null = null;
  let setupError: unknown = null;
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  try {
    const create = (size: number, usage: GPUBufferUsageFlags, mappedAtCreation = false) => {
      const buf = device.createBuffer({ size: Math.max(16, size), usage, mappedAtCreation });
      owned.push(buf);
      return buf;
    };
    const upload = (rows: PackedRows): GPUBuffer => {
      const buf = create(rows.data.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      device.queue.writeBuffer(buf, 0, rows.data as Float32Array<ArrayBuffer>);
      return buf;
    };
    const trainBuf = upload(train);
    const queryBuf = selfFirst ? trainBuf : upload(q);
    const idxBuf = create(outBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    // Every list starts full of FLT_MAX sentinels (see knn.wgsl).
    const distBuf = create(outBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, true);
    new Float32Array(distBuf.getMappedRange()).fill(FLT_MAX);
    distBuf.unmap();
    const idxRead = create(outBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const distRead = create(outBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const uniform = create(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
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

    const rowBytes = train.dim4 * 16;
    const tileRows = Math.max(
      1,
      Math.min(train.n, opts.tileRows ?? Math.ceil((1 << 20) / rowBytes))
    );
    const budget = opts.workPerDispatch ?? 2e9;
    const maxRows = device.limits.maxComputeWorkgroupsPerDimension * WORKGROUP_SIZE;
    const params = new Uint32Array(8);
    // Tiles in ascending order: the shader's tie rule relies on it.
    for (let trainStart = 0; trainStart < train.n; trainStart += tileRows) {
      const trainEnd = Math.min(train.n, trainStart + tileRows);
      const perRow = (trainEnd - trainStart) * train.dim4;
      const rowsPerDispatch = Math.min(
        maxRows,
        Math.max(WORKGROUP_SIZE, Math.floor(budget / perRow / WORKGROUP_SIZE) * WORKGROUP_SIZE)
      );
      for (let rowOffset = 0; rowOffset < q.n; rowOffset += rowsPerDispatch) {
        const rows = Math.min(rowsPerDispatch, q.n - rowOffset);
        params.set([q.n, train.dim4, k, rowOffset, selfFirst ? 1 : 0, trainStart, trainEnd, 0]);
        // Queue writes and submits run in order, so each dispatch sees its own
        // parameters.
        device.queue.writeBuffer(uniform, 0, params);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(rows / WORKGROUP_SIZE));
        pass.end();
        device.queue.submit([encoder.finish()]);
      }
    }
    const copy = device.createCommandEncoder();
    copy.copyBufferToBuffer(idxBuf, 0, idxRead, 0, outBytes);
    copy.copyBufferToBuffer(distBuf, 0, distRead, 0, outBytes);
    device.queue.submit([copy.finish()]);
    readBuffers = [idxRead, distRead];
    mapped = Promise.all([idxRead.mapAsync(GPUMapMode.READ), distRead.mapAsync(GPUMapMode.READ)]);
    // Awaited after the error scopes; don't report it as unhandled meanwhile.
    mapped.catch(() => {});
  } catch (err) {
    setupError = err;
  }
  const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);

  try {
    const [validation, oom] = await scopes;
    if (setupError) throw setupError;
    const error = oom ?? validation;
    if (error) throw new Error(`gpuKnn: ${error.message}`);
    await mapped;
    const [idxRead, distRead] = readBuffers!;
    const indices = new Uint32Array(idxRead.getMappedRange().slice(0));
    const dists = new Float32Array(distRead.getMappedRange().slice(0));
    return { indices, dists };
  } finally {
    for (const b of owned) b.destroy();
  }
}
