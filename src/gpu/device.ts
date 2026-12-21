/**
 * WebGPU device management — handles adapter/device acquisition and
 * provides a single shared device instance, plus the compute pipelines
 * compiled for it.
 */

import sgdShaderCode from './shaders/sgd.wgsl?raw';
import applyForcesShaderCode from './shaders/apply-forces.wgsl?raw';
import descentShaderCode from './shaders/nn-descent.wgsl?raw';
import knnShaderCode from './shaders/knn.wgsl?raw';
import type { KnnKernel } from '../metric.js';

/** @internal */
export function gpuFailure(error: unknown): Error {
  const message = error instanceof Error ? error.message : String(error);
  return new Error(`UMAP: backend 'gpu' was requested but WebGPU failed: ${message}`, {
    cause: error,
  });
}

let cachedDevice: GPUDevice | null = null;
let pendingDevice: Promise<GPUDevice | null> | null = null;

/**
 * Request and cache a WebGPU device. Returns null if WebGPU is not available.
 *
 * @internal Stripped from the emitted declarations (`stripInternal`) so the
 * published types don't require `@webgpu/types` in consumer projects.
 */
export async function getGPUDevice(): Promise<GPUDevice | null> {
  if (cachedDevice) return cachedDevice;
  if (pendingDevice) return pendingDevice;

  if (typeof navigator === 'undefined' || !navigator.gpu) {
    return null;
  }

  // Concurrent callers share one request instead of creating several devices.
  pendingDevice = (async () => {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return null;
    // The graph and NN-descent data can exceed the default buffer limits.
    // Exact k-NN also supports streaming over the device's limits.
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    cachedDevice = device;
    // Clear the device and everything compiled for it if the device is lost.
    device.lost.then(() => {
      if (cachedDevice === device) cachedDevice = null;
      pipelineCache.delete(device);
      knnPipelineCache.delete(device);
    });
    return device;
  })();
  try {
    return await pendingDevice;
  } finally {
    pendingDevice = null;
  }
}

/** The two compute pipelines of one SGD epoch. @internal */
export interface SgdPipelines {
  sgd: GPUComputePipeline;
  applyForces: GPUComputePipeline;
}

const pipelineCache = new WeakMap<GPUDevice, Promise<SgdPipelines>>();

/**
 * The SGD and apply-forces compute pipelines for `device`, compiled once per
 * device and reused by every fit (shader compilation is the slowest part of
 * starting a GPU run). The entry is dropped when the device is lost, and when
 * compilation fails so a later call can retry.
 *
 * @internal
 */
export function getSgdPipelines(device: GPUDevice): Promise<SgdPipelines> {
  let entry = pipelineCache.get(device);
  if (!entry) {
    entry = (async () => ({
      sgd: await createPipeline(device, sgdShaderCode),
      applyForces: await createPipeline(device, applyForcesShaderCode),
    }))();
    pipelineCache.set(device, entry);
    entry.catch(() => {
      if (pipelineCache.get(device) === entry) pipelineCache.delete(device);
    });
  }
  return entry;
}

const knnPipelineCache = new WeakMap<GPUDevice, Map<string, Promise<GPUComputePipeline>>>();

/**
 * Compile each combination of search algorithm and distance kernel once per
 * device. The split variant handles a matrix spanning several GPU buffers.
 *
 * @internal
 */
export function getKnnPipeline(
  device: GPUDevice,
  kernel: KnnKernel = 'sqeuclidean',
  variant: 'exact' | 'descent' | 'split' = 'exact'
): Promise<GPUComputePipeline> {
  let pipelines = knnPipelineCache.get(device);
  if (!pipelines) {
    pipelines = new Map();
    knnPipelineCache.set(device, pipelines);
  }
  const cache = pipelines;
  const key = variant + '-' + kernel;
  let entry = cache.get(key);
  if (!entry) {
    const constants: Record<string, number> = {};
    if (kernel === 'manhattan') constants.MANHATTAN = 1;
    if (variant === 'split') constants.SPLIT = 1;
    entry = createPipeline(
      device,
      variant === 'exact' ? knnShaderCode : descentShaderCode,
      constants
    );
    cache.set(key, entry);
    entry.catch(() => {
      if (cache.get(key) === entry) cache.delete(key);
    });
  }
  return entry;
}

function createPipeline(
  device: GPUDevice,
  code: string,
  constants?: Record<string, number>
): Promise<GPUComputePipeline> {
  const descriptor: GPUComputePipelineDescriptor = {
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code }),
      entryPoint: 'main',
      ...(constants ? { constants } : {}),
    },
  };
  // The async variant compiles without blocking the main thread.
  return typeof device.createComputePipelineAsync === 'function'
    ? device.createComputePipelineAsync(descriptor)
    : Promise.resolve(device.createComputePipeline(descriptor));
}

/**
 * Fast synchronous heuristic: returns `true` if `navigator.gpu` exists.
 *
 * **Caveat (Bug 13):** `navigator.gpu` being truthy does NOT guarantee that a
 * WebGPU adapter can be acquired — `requestAdapter()` may still return `null`
 * (no compatible hardware, or the browser has disabled WebGPU for the page).
 * Use `checkWebGPUAvailable()` for a reliable async check, or rely on the
 * `try/catch` around `GPUSgd.init()` in the calling code.
 */
export function isWebGPUAvailable(): boolean {
  return typeof navigator !== 'undefined' && !!navigator.gpu;
}

/**
 * Reliably check whether WebGPU is usable in the current environment by
 * attempting to acquire an adapter via `getGPUDevice()`.
 *
 * Unlike the synchronous `isWebGPUAvailable()`, this actually calls
 * `navigator.gpu.requestAdapter()` and returns `false` if the adapter is
 * unavailable (no compatible GPU, browser policy, etc.).
 *
 * The result is automatically cached — repeated calls are free.
 */
export async function checkWebGPUAvailable(): Promise<boolean> {
  return (await getGPUDevice()) !== null;
}
