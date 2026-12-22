import {
  dispatchKnn,
  MAX_DISPATCH_WORK,
  MAX_QUEUED_WORK,
  rowsPerDispatch,
  runGpuBatches,
  uploadStorage,
  type CreateBuffer,
} from './batches.js';
import { getKnnPipeline } from './device.js';
import type { DescentPlan } from '../nn-descent.js';
import type { KnnKernel } from '../metric.js';

/**
 * Smallest row, in blocks of 16 floats, searched with the shader's `WIDE`
 * loops. Below 256 dimensions, tracking the candidates already seen can cost
 * more than the repeated distances it saves.
 */
const WIDE_MIN_STRIDE = 16;

/**
 * Copy the first `k` columns of `n × width` lists on the GPU into `indices` and
 * `distances`, without the "new link" flags of the search.
 *
 * @internal
 */
export function* readLists(
  device: GPUDevice,
  create: CreateBuffer,
  from: { ids: GPUBuffer; distances: GPUBuffer; n: number; width: number },
  k: number,
  indices: Uint32Array | Int32Array,
  dists: Float32Array
): Generator<Promise<unknown>, void> {
  const { n, width } = from;
  const { COPY_DST, MAP_READ } = GPUBufferUsage;
  // Bound staging memory even when width is larger than the requested k.
  const bytesPerRow = width * 4;
  const chunk = Math.min(n, Math.max(1, Math.floor((16 << 20) / bytesPerRow)));
  const indicesRead = create(chunk * bytesPerRow, MAP_READ | COPY_DST);
  const distancesRead = create(chunk * bytesPerRow, MAP_READ | COPY_DST);
  for (let offset = 0; offset < n; offset += chunk) {
    const count = Math.min(chunk, n - offset);
    const bytes = count * bytesPerRow;
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(from.ids, offset * bytesPerRow, indicesRead, 0, bytes);
    encoder.copyBufferToBuffer(from.distances, offset * bytesPerRow, distancesRead, 0, bytes);
    device.queue.submit([encoder.finish()]);
    yield Promise.all([
      indicesRead.mapAsync(GPUMapMode.READ, 0, bytes),
      distancesRead.mapAsync(GPUMapMode.READ, 0, bytes),
    ]);
    const ids = new Uint32Array(indicesRead.getMappedRange(0, bytes));
    const values = new Float32Array(distancesRead.getMappedRange(0, bytes));
    for (let i = 0; i < count; i++) {
      for (let j = 0; j < k; j++) {
        indices[(offset + i) * k + j] = ids[i * width + j] & 0x7fffffff;
        dists[(offset + i) * k + j] = values[i * width + j];
      }
    }
    indicesRead.unmap();
    distancesRead.unmap();
  }
}

/** @internal */
export async function gpuDescent(
  device: GPUDevice,
  train: Float32Array,
  dim: number,
  k: number,
  kernel: KnnKernel,
  plan: DescentPlan,
  signal?: AbortSignal,
  bufferLimit = Infinity
) {
  const { n, width } = plan;
  const batches = await descent(device, train, dim, kernel, plan, signal, bufferLimit);
  const indices = new Uint32Array(n * k);
  const dists = new Float32Array(n * k);
  await runGpuBatches(
    device,
    function* (create) {
      const [ids, distances] = yield* batches(create);
      yield* readLists(device, create, { ids, distances, n, width }, k, indices, dists);
    },
    signal
  );
  return { indices, dists };
}

/**
 * `gpuDescent` that leaves its `n × plan.width` lists on the GPU, for the
 * caller to destroy: ids, possibly with the "new link" flag, and raw values of
 * the kernel. `plan.forest` may be such an id buffer of an earlier call.
 *
 * @internal
 */
export async function gpuDescentLists(
  device: GPUDevice,
  train: Float32Array,
  dim: number,
  kernel: KnnKernel,
  plan: ResidentPlan,
  signal?: AbortSignal
): Promise<{ ids: GPUBuffer; distances: GPUBuffer }> {
  const batches = await descent(device, train, dim, kernel, plan, signal);
  const [ids, distances] = await runGpuBatches(device, batches, signal);
  return { ids, distances };
}

/** A plan whose starting lists may be on the GPU. @internal */
export type ResidentPlan = Omit<DescentPlan, 'forest'> & { forest: Uint32Array | GPUBuffer };

/** The dispatches of a descent; the generator returns its id and distance buffers. */
async function descent(
  device: GPUDevice,
  train: Float32Array,
  dim: number,
  kernel: KnnKernel,
  plan: ResidentPlan,
  signal?: AbortSignal,
  bufferLimit = Infinity
) {
  const { n, width, leaf, trees, forest, rounds, salt } = plan;
  const stride = Math.ceil(dim / 16);
  const rowBytes = stride * 64;
  const graphBytes = n * width * 4;

  const limit = Math.min(
    device.limits.maxStorageBufferBindingSize,
    device.limits.maxBufferSize,
    bufferLimit
  );
  // Random access needs resident rows. WebGPU allows eight storage bindings,
  // four of which remain after the forest, index lists and distances.
  const rowsPerBuffer = Math.min(n, Math.floor(limit / rowBytes));
  if (
    Math.max(graphBytes, forest instanceof Uint32Array ? forest.byteLength : 0) > limit ||
    n > 4 * rowsPerBuffer
  ) {
    throw new Error(`NN-descent exceeds this device's ${limit}-byte storage buffer limit`);
  }
  const pipeline = await getKnnPipeline(
    device,
    kernel,
    rowsPerBuffer < n ? 'split' : 'descent',
    stride >= WIDE_MIN_STRIDE
  );
  signal?.throwIfAborted();
  return batches;

  function* batches(create: CreateBuffer): Generator<Promise<unknown>, GPUBuffer[]> {
    const { STORAGE, COPY_SRC, COPY_DST, UNIFORM } = GPUBufferUsage;
    const pages: GPUBuffer[] = [];
    for (let start = 0; start < n; start += rowsPerBuffer) {
      const count = Math.min(rowsPerBuffer, n - start);
      const data = create(count * rowBytes, STORAGE, true);
      const packed = new Float32Array(data.getMappedRange());
      if (dim === stride * 16) packed.set(train.subarray(start * dim, (start + count) * dim));
      else
        for (let i = 0; i < count; i++) {
          packed.set(train.subarray((start + i) * dim, (start + i + 1) * dim), i * stride * 16);
        }
      data.unmap();
      pages.push(data);
    }
    // Reuse the first read-only binding for unused pages.
    while (pages.length < 4) pages.push(pages[0]);
    const seeds = forest instanceof Uint32Array ? uploadStorage(create, forest) : forest;
    // Round 0 reads no previous lists, so without other rounds one buffer is enough.
    const lists = Array.from({ length: rounds > 0 ? 2 : 1 }, () =>
      create(graphBytes, STORAGE | COPY_SRC)
    );
    const distances = create(graphBytes, STORAGE | COPY_SRC);
    const params = create(48, UNIFORM | COPY_DST);
    const groups = lists.map((output, i) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [params, ...pages, seeds, lists[1 - i] ?? seeds, output, distances].map(
          (buffer, binding) => ({ binding, resource: { buffer } })
        ),
      })
    );
    const maxGroups = device.limits.maxComputeWorkgroupsPerDimension;
    const paramsData = new Uint32Array([n, stride, width, leaf, trees, 0, 0, rowsPerBuffer, salt]);
    let queued = 0;
    for (let round = 0; round <= rounds; round++) {
      paramsData[5] = round;
      const candidates = round === 0 ? leaf * trees || width : width * width;
      const perRow = candidates * stride * 4;
      const batch = rowsPerDispatch(maxGroups, MAX_DISPATCH_WORK / perRow);
      for (let offset = 0; offset < n; offset += batch) {
        if (queued >= MAX_QUEUED_WORK) {
          yield device.queue.onSubmittedWorkDone();
          queued = 0;
        }
        const rows = Math.min(n - offset, batch);
        queued += rows * perRow;
        paramsData[6] = offset;
        device.queue.writeBuffer(params, 0, paramsData);
        dispatchKnn(device, pipeline, groups[round % 2], rows);
      }
    }
    return [lists[rounds % 2], distances];
  }
}
