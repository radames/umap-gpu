/**
 * Run synchronous blocks of GPU commands separated by asynchronous checkpoints
 * (e.g. queue drains or readbacks). Pop both device-wide scopes before every
 * await so concurrent fits cannot intercept each other's errors. The caller
 * owns the buffers and releases them in a finally block around this call.
 *
 * @internal
 */
export async function runGpuBatches(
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
