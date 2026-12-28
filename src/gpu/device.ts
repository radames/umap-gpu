/**
 * WebGPU device management — handles adapter/device acquisition and
 * provides a single shared device instance, plus the compute pipelines
 * compiled for it.
 */

import sgdShaderCode from './shaders/sgd.wgsl?raw';
import applyForcesShaderCode from './shaders/apply-forces.wgsl?raw';
import descentShaderCode from './shaders/nn-descent.wgsl?raw';
import knnShaderCode from './shaders/knn.wgsl?raw';
import blockKnnShaderCode from './shaders/knn-blocks.wgsl?raw';
import graphShaderCode from './shaders/fuzzy-graph.wgsl?raw';
import type { UMAPBackend } from '../layout-run.js';
import type { KnnKernel } from '../metric.js';

/** @internal */
export function gpuFailure(error: unknown): Error {
  const message = error instanceof Error ? error.message : String(error);
  return new Error(`UMAP: backend 'gpu' was requested but WebGPU failed: ${message}`, {
    cause: error,
  });
}

/**
 * After a GPU stage failed with `err`: rethrow if the call was aborted or
 * `backend` requires the GPU, else warn, and the caller continues on the CPU.
 *
 * @internal
 */
export function fallBackToCpu(
  err: unknown,
  backend: UMAPBackend,
  stage: string,
  signal?: AbortSignal
): void {
  if (signal?.aborted) throw err;
  if (backend === 'gpu') throw gpuFailure(err);
  console.warn(`WebGPU ${stage} failed, falling back to CPU:`, err);
}

let cachedDevice: GPUDevice | null = null;
let pendingDevice: Promise<GPUDevice | null> | null = null;
const lostDevices = new WeakSet<GPUDevice>();

/** Whether `device`, and with it every buffer made on it, was lost. @internal */
export function isDeviceLost(device: GPUDevice): boolean {
  return lostDevices.has(device);
}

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
      lostDevices.add(device);
      if (cachedDevice === device) cachedDevice = null;
      pipelineCache.delete(device);
      knnPipelineCache.delete(device);
      graphPipelineCache.delete(device);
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

const pipelineCache = new WeakMap<GPUDevice, Map<number, Promise<SgdPipelines>>>();

/**
 * The SGD and apply-forces pipelines for `device`, compiled once per device and
 * `nComponents` (a constant in the SGD shader). An entry is dropped when the
 * device is lost, and when compilation fails so a later call can retry.
 *
 * @internal
 */
export function getSgdPipelines(device: GPUDevice, nComponents: number): Promise<SgdPipelines> {
  let cache = pipelineCache.get(device);
  if (!cache) {
    cache = new Map();
    pipelineCache.set(device, cache);
  }
  const pipelines = cache;
  let entry = pipelines.get(nComponents);
  if (!entry) {
    entry = Promise.all([
      createPipeline(device, `const N_COMPONENTS = ${nComponents}u;\n${sgdShaderCode}`),
      createPipeline(device, applyForcesShaderCode),
    ]).then(([sgd, applyForces]) => ({ sgd, applyForces }));
    pipelines.set(nComponents, entry);
    entry.catch(() => {
      if (pipelines.get(nComponents) === entry) pipelines.delete(nComponents);
    });
  }
  return entry;
}

const knnPipelineCache = new WeakMap<GPUDevice, Map<string, Promise<GPUComputePipeline>>>();

/**
 * Compile each combination of search algorithm and distance kernel once per
 * device. The split variant handles a matrix spanning several GPU buffers;
 * `wide` selects the NN-descent loops for high-dimensional rows.
 *
 * @internal
 */
export function getKnnPipeline(
  device: GPUDevice,
  kernel: KnnKernel = 'sqeuclidean',
  variant: 'exact' | 'descent' | 'split' = 'exact',
  wide = false
): Promise<GPUComputePipeline> {
  const constants: Record<string, number> = {};
  if (kernel === 'manhattan') constants.MANHATTAN = 1;
  if (variant === 'split') constants.SPLIT = 1;
  if (wide) constants.WIDE = 1;
  return cachedKnnPipeline(
    device,
    variant + '-' + kernel + (wide ? '-wide' : ''),
    variant === 'exact' ? knnShaderCode : descentShaderCode,
    constants
  );
}

/** The search of `gpuBlockKnn` for rows of `width` vec4s. @internal */
export function getBlockKnnPipeline(
  device: GPUDevice,
  kernel: KnnKernel,
  width: number
): Promise<GPUComputePipeline> {
  const constants: Record<string, number> = { WIDTH: width };
  if (kernel === 'manhattan') constants.MANHATTAN = 1;
  return cachedKnnPipeline(device, `blocks-${kernel}-${width}`, blockKnnShaderCode, constants);
}

function cachedKnnPipeline(
  device: GPUDevice,
  key: string,
  code: string,
  constants: Record<string, number>
): Promise<GPUComputePipeline> {
  let pipelines = knnPipelineCache.get(device);
  if (!pipelines) {
    pipelines = new Map();
    knnPipelineCache.set(device, pipelines);
  }
  const cache = pipelines;
  let entry = cache.get(key);
  if (!entry) {
    entry = createPipeline(device, code, constants);
    cache.set(key, entry);
    entry.catch(() => {
      if (cache.get(key) === entry) cache.delete(key);
    });
  }
  return entry;
}

/** The passes of fuzzy-graph.wgsl. @internal */
export interface GraphPipelines {
  strengths: GPUComputePipeline;
  combine: GPUComputePipeline;
  schedule: GPUComputePipeline;
}

const graphPipelineCache = new WeakMap<GPUDevice, Promise<GraphPipelines>>();

/** Compile the fuzzy-graph passes once per device. @internal */
export function getGraphPipelines(device: GPUDevice): Promise<GraphPipelines> {
  let entry = graphPipelineCache.get(device);
  if (!entry) {
    entry = Promise.all(
      ['strengths', 'combine', 'schedule'].map((pass) =>
        createPipeline(device, graphShaderCode, undefined, pass)
      )
    ).then(([strengths, combine, schedule]) => ({ strengths, combine, schedule }));
    graphPipelineCache.set(device, entry);
    entry.catch(() => graphPipelineCache.delete(device));
  }
  return entry;
}

function createPipeline(
  device: GPUDevice,
  code: string,
  constants?: Record<string, number>,
  entryPoint = 'main'
): Promise<GPUComputePipeline> {
  const descriptor: GPUComputePipelineDescriptor = {
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code }),
      entryPoint,
      ...(constants ? { constants } : {}),
    },
  };
  // The async variant compiles without blocking the main thread.
  return typeof device.createComputePipelineAsync === 'function'
    ? device.createComputePipelineAsync(descriptor)
    : Promise.resolve(device.createComputePipeline(descriptor));
}

/**
 * Check whether the browser exposes `navigator.gpu`. Use `checkWebGPUAvailable()`
 * to check whether the browser can also provide a device.
 */
export function isWebGPUAvailable(): boolean {
  return typeof navigator !== 'undefined' && !!navigator.gpu;
}

/** Request a WebGPU device, reusing the cached device when available. */
export async function checkWebGPUAvailable(): Promise<boolean> {
  return (await getGPUDevice()) !== null;
}
