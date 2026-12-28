import { dispatchKnn, rowsPerDispatch, runGpuBatches, uploadStorage } from './batches.js';
import { getBlockKnnPipeline } from './device.js';
import { readLists } from './nn-descent.js';
import type { KnnKernel } from '../metric.js';
import type { GpuKnnResult } from './knn.js';

/** Rows per block. */
const BLOCK = 64;

/**
 * Most dimensions and fewest points searched by blocks. With more dimensions
 * the boxes exclude little unless the data has structure; with fewer points
 * computing every distance takes a few milliseconds.
 */
const MAX_DIM = 8;
const MIN_POINTS = 4096;

/** Whether `gpuBlockKnn` is the faster search and fits the device. @internal */
export function useBlocks(device: GPUDevice, n: number, dim: number, k: number): boolean {
  const { maxStorageBufferBindingSize, maxBufferSize } = device.limits;
  const largest = n * 4 * Math.max(k, 4 * Math.ceil(dim / 4));
  return (
    dim <= MAX_DIM &&
    n >= MIN_POINTS &&
    largest <= Math.min(maxStorageBufferBindingSize, maxBufferSize)
  );
}

/** Bounds one dispatch as in `gpuKnn`, in case no block can be skipped. */
const MAX_DISPATCH_WORK = 2e9;
const MAX_QUEUED_WORK = 32e9;

/**
 * Sort rows into blocks of `block` nearby points (the last may be shorter):
 * split at a block boundary near the median of the widest axis, down to single
 * blocks. Returns the row at each position.
 *
 * @internal
 */
export async function blockOrder(
  data: Float32Array,
  n: number,
  dim: number,
  block: number,
  checkpoint: () => Promise<void>
): Promise<Uint32Array> {
  let deadline = performance.now() + 32;
  const order = new Uint32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  const keys = new Float32Array(n);
  const stack = [0, n];
  while (stack.length) {
    const end = stack.pop()!;
    const start = stack.pop()!;
    if (end - start <= block) continue;
    let axis = 0;
    let widest = -1;
    for (let d = 0; d < dim; d++) {
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = start; i < end; i++) {
        const v = data[order[i] * dim + d];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      if (hi - lo > widest) {
        widest = hi - lo;
        axis = d;
      }
    }
    // Copies of one point stay in ascending order.
    if (widest === 0) continue;
    for (let i = start; i < end; i++) keys[i] = data[order[i] * dim + axis];
    const mid = start + Math.ceil((end - start) / block / 2) * block;
    // Quickselect. Both cursors move on equal keys.
    let lo = start;
    let hi = end - 1;
    while (lo < hi) {
      const pivot = keys[(lo + hi) >> 1];
      let i = lo;
      let j = hi;
      while (i <= j) {
        while (keys[i] < pivot) i++;
        while (keys[j] > pivot) j--;
        if (i <= j) {
          const key = keys[i];
          keys[i] = keys[j];
          keys[j] = key;
          const row = order[i];
          order[i++] = order[j];
          order[j--] = row;
        }
      }
      if (mid <= j) hi = j;
      else if (mid >= i) lo = i;
      else break;
    }
    stack.push(start, mid, mid, end);
    if (performance.now() >= deadline) {
      await checkpoint();
      deadline = performance.now() + 32;
    }
  }
  return order;
}

/**
 * `gpuKnn` of a training set with at most 16 dimensions: the same lists, from
 * far fewer distances. `useBlocks` tells when to use it.
 *
 * @internal
 */
export async function gpuBlockKnn(
  device: GPUDevice,
  data: Float32Array,
  n: number,
  dim: number,
  k: number,
  kernel: KnnKernel,
  checkpoint: () => Promise<void>,
  signal?: AbortSignal
): Promise<GpuKnnResult> {
  const width = Math.ceil(dim / 4);
  const stride = width * 4;
  const blocks = Math.ceil(n / BLOCK);
  const pipeline = await getBlockKnnPipeline(device, kernel, width);
  signal?.throwIfAborted();

  const order = new Uint32Array(n + blocks);
  order.set(await blockOrder(data, n, dim, BLOCK, checkpoint));
  const rows = new Float32Array(n * stride);
  const boxes = new Float32Array(blocks * 2 * stride);
  for (let b = 0; b < blocks; b++) {
    const box = b * 2 * stride;
    boxes.fill(Infinity, box, box + dim);
    boxes.fill(-Infinity, box + stride, box + stride + dim);
    let first = n;
    for (let i = b * BLOCK; i < Math.min(n, (b + 1) * BLOCK); i++) {
      if (order[i] < first) first = order[i];
      for (let d = 0; d < dim; d++) {
        const v = data[order[i] * dim + d];
        rows[i * stride + d] = v;
        if (v < boxes[box + d]) boxes[box + d] = v;
        if (v > boxes[box + stride + d]) boxes[box + stride + d] = v;
      }
    }
    order[n + b] = first;
  }

  const indices = new Uint32Array(n * k);
  const dists = new Float32Array(n * k);
  await runGpuBatches(
    device,
    function* (create) {
      const { STORAGE, COPY_SRC, COPY_DST, UNIFORM } = GPUBufferUsage;
      const params = create(32, UNIFORM | COPY_DST);
      const inputs = [rows, boxes, order].map((values) => uploadStorage(create, values));
      const ids = create(n * k * 4, STORAGE | COPY_SRC);
      const distances = create(n * k * 4, STORAGE | COPY_SRC);
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [params, ...inputs, ids, distances].map((buffer, binding) => ({
          binding,
          resource: { buffer },
        })),
      });
      const perRow = n * width;
      const batch = rowsPerDispatch(
        device.limits.maxComputeWorkgroupsPerDimension,
        MAX_DISPATCH_WORK / perRow
      );
      let queued = 0;
      for (let offset = 0; offset < n; offset += batch) {
        if (queued >= MAX_QUEUED_WORK) {
          yield device.queue.onSubmittedWorkDone();
          queued = 0;
        }
        const count = Math.min(batch, n - offset);
        device.queue.writeBuffer(params, 0, new Uint32Array([n, k, BLOCK, blocks, offset, 1]));
        dispatchKnn(device, pipeline, group, count);
        queued += count * perRow;
      }
      yield* readLists(device, create, { ids, distances, n, width: k }, k, indices, dists);
    },
    signal
  );
  return { indices, dists };
}
