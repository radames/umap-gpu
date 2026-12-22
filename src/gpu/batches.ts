/** @internal */
export type CreateBuffer = (
  size: number,
  usage: GPUBufferUsageFlags,
  mappedAtCreation?: boolean
) => GPUBuffer;

/**
 * Own the buffers of `batches` across queue drains and readbacks. Every buffer
 * is destroyed at the end, except those the generator returns: the promise
 * resolves to them, and they belong to the caller.
 *
 * @internal
 */
export async function runGpuBatches(
  device: GPUDevice,
  batches: (create: CreateBuffer) => Generator<Promise<unknown>, GPUBuffer[] | void>,
  signal?: AbortSignal
): Promise<GPUBuffer[]> {
  const owned: GPUBuffer[] = [];
  const create: CreateBuffer = (size, usage, mappedAtCreation = false) => {
    const buffer = device.createBuffer({ size, usage, mappedAtCreation });
    owned.push(buffer);
    return buffer;
  };
  let kept: GPUBuffer[] = [];
  try {
    kept = (await submitBatches(device, batches(create), signal)) ?? [];
    return kept;
  } finally {
    for (const buffer of owned) if (!kept.includes(buffer)) buffer.destroy();
  }
}

// Pop device-wide scopes before each await so concurrent fits cannot
// intercept one another's errors.
async function submitBatches(
  device: GPUDevice,
  batches: Generator<Promise<unknown>, GPUBuffer[] | void>,
  signal?: AbortSignal
): Promise<GPUBuffer[] | void> {
  signal?.throwIfAborted();
  while (true) {
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let step: IteratorResult<Promise<unknown>, GPUBuffer[] | void>;
    try {
      step = batches.next();
    } catch (error) {
      await Promise.all([device.popErrorScope(), device.popErrorScope()]);
      throw error;
    }
    // Mapping an invalid buffer can fail alongside an error in a scope.
    // Prefer the device's explanation over the secondary mapAsync failure.
    const [validation, oom, checkpoint] = await Promise.allSettled([
      device.popErrorScope(),
      device.popErrorScope(),
      step.value,
    ]);
    signal?.throwIfAborted();
    for (const scope of [oom, validation]) {
      if (scope.status === 'rejected') throw scope.reason;
      if (scope.value) throw new Error(scope.value.message);
    }
    if (checkpoint.status === 'rejected') throw checkpoint.reason;
    if (step.done) return step.value;
  }
}

/** Allocate a storage buffer holding `data`. @internal */
export function uploadStorage(
  create: CreateBuffer,
  data: Uint32Array | Int32Array | Float32Array
): GPUBuffer {
  const buffer = create(data.byteLength, GPUBufferUsage.STORAGE, true);
  new Uint32Array(buffer.getMappedRange()).set(
    new Uint32Array(data.buffer, data.byteOffset, data.length)
  );
  buffer.unmap();
  return buffer;
}

/** Bounds the cost of one dispatch, in float operations. @internal */
export const MAX_DISPATCH_WORK = 1e8;
/**
 * The same for the work queued between two waits: Chrome can lose the device if
 * several seconds of dependent dispatches are queued together, even when each
 * is short.
 *
 * @internal
 */
export const MAX_QUEUED_WORK = 8e8;

// The shaders dispatched here run one invocation per point.
const WORKGROUP_SIZE = 64;

/** Round the work budget down to whole workgroups, with at least one group. @internal */
export function rowsPerDispatch(maxGroups: number, rowBudget: number): number {
  return WORKGROUP_SIZE * Math.max(1, Math.min(maxGroups, Math.floor(rowBudget / WORKGROUP_SIZE)));
}

/** @internal */
export function dispatchKnn(
  device: GPUDevice,
  pipeline: GPUComputePipeline,
  group: GPUBindGroup,
  rows: number
): void {
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(Math.ceil(rows / WORKGROUP_SIZE));
  pass.end();
  device.queue.submit([encoder.finish()]);
}
