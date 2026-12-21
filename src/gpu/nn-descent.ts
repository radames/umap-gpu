import { runGpuBatches, dispatchKnn, rowsPerDispatch, type CreateBuffer } from './batches.js';
import { getKnnPipeline } from './device.js';
import type { DescentPlan } from '../nn-descent.js';
import type { KnnKernel } from '../metric.js';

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
  const { n, width, leaf, trees, forest, rounds } = plan;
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
  if (Math.max(graphBytes, forest.byteLength) > limit || n > 4 * rowsPerBuffer) {
    throw new Error(`NN-descent exceeds this device's ${limit}-byte storage buffer limit`);
  }
  const pipeline = await getKnnPipeline(device, kernel, rowsPerBuffer < n ? 'split' : 'descent');
  signal?.throwIfAborted();
  const indices = new Uint32Array(n * k);
  const dists = new Float32Array(n * k);
  await runGpuBatches(device, batches, signal);
  return { indices, dists };

  function* batches(create: CreateBuffer): Generator<Promise<unknown>, void> {
    const { STORAGE, COPY_SRC, COPY_DST, UNIFORM, MAP_READ } = GPUBufferUsage;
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
    const seeds = create(forest.byteLength, STORAGE, true);
    new Uint32Array(seeds.getMappedRange()).set(forest);
    seeds.unmap();
    const lists = [create(graphBytes, STORAGE | COPY_SRC), create(graphBytes, STORAGE | COPY_SRC)];
    const distances = create(graphBytes, STORAGE | COPY_SRC);
    const params = create(32, UNIFORM | COPY_DST);
    const groups = lists.map((output, i) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [params, ...pages, seeds, lists[1 - i], output, distances].map(
          (buffer, binding) => ({ binding, resource: { buffer } })
        ),
      })
    );
    // Bound the cost of a single dispatch even for wide embeddings.
    const maxGroups = device.limits.maxComputeWorkgroupsPerDimension;
    const paramsData = new Uint32Array([n, stride, width, leaf, trees, 0, 0, rowsPerBuffer]);
    let queued = 0;
    for (let round = 0; round <= rounds; round++) {
      paramsData[5] = round;
      const candidates = round === 0 ? leaf * trees : width * width;
      const perRow = candidates * stride * 4;
      const batch = rowsPerDispatch(maxGroups, 1e8 / perRow);
      for (let offset = 0; offset < n; offset += batch) {
        // Chrome can lose the device if several seconds of dependent
        // dispatches are queued together, even when each is short.
        if (queued >= 8e8) {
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
    // Bound staging memory even when width is larger than the requested k.
    const bytesPerRow = width * 4;
    const chunk = Math.min(n, Math.max(1, Math.floor((16 << 20) / bytesPerRow)));
    const indicesRead = create(chunk * bytesPerRow, MAP_READ | COPY_DST);
    const distancesRead = create(chunk * bytesPerRow, MAP_READ | COPY_DST);
    for (let offset = 0; offset < n; offset += chunk) {
      const count = Math.min(chunk, n - offset);
      const bytes = count * bytesPerRow;
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(lists[rounds % 2], offset * bytesPerRow, indicesRead, 0, bytes);
      encoder.copyBufferToBuffer(distances, offset * bytesPerRow, distancesRead, 0, bytes);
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
}
