/** @internal */
export type CreateBuffer = (
  size: number,
  usage: GPUBufferUsageFlags,
  mappedAtCreation?: boolean
) => GPUBuffer;

/** Own the search buffers across queue drains and readbacks. @internal */
export async function runGpuBatches(
  device: GPUDevice,
  batches: (create: CreateBuffer) => Generator<Promise<unknown>, void>,
  signal?: AbortSignal
): Promise<void> {
  const owned: GPUBuffer[] = [];
  const create: CreateBuffer = (size, usage, mappedAtCreation = false) => {
    const buffer = device.createBuffer({ size, usage, mappedAtCreation });
    owned.push(buffer);
    return buffer;
  };
  try {
    await submitBatches(device, batches(create), signal);
  } finally {
    for (const buffer of owned) buffer.destroy();
  }
}

// Pop device-wide scopes before each await so concurrent fits cannot
// intercept one another's errors.
async function submitBatches(
  device: GPUDevice,
  batches: Generator<Promise<unknown>, void>,
  signal?: AbortSignal
): Promise<void> {
  signal?.throwIfAborted();
  while (true) {
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let step: IteratorResult<Promise<unknown>, void>;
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
    if (step.done) return;
  }
}

// Both k-NN shaders run one invocation per query.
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
