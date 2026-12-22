import type { ActiveKnnAlgorithm, KnnLists } from '../knn.js';
import type { DistanceConversion } from '../metric.js';
import { runGpuBatches } from './batches.js';
import { isDeviceLost } from './device.js';
import { readLists } from './nn-descent.js';

/**
 * Refined neighbor lists that stay on the GPU, where the fuzzy graph and the
 * next refinement read them. `read()` copies them to the CPU when something
 * there needs them. Owns its two buffers until `destroy()`.
 *
 * @internal
 */
export class ResidentKnn {
  readonly backend = 'gpu';
  private destroyed = false;
  private lists: Promise<KnnLists> | null = null;

  constructor(
    readonly device: GPUDevice,
    /** `nRows × k`, possibly with the "new link" flag of the search. */
    readonly ids: GPUBuffer,
    /** Raw values of the search; `conversion` gives the distances. */
    readonly distances: GPUBuffer,
    readonly nRows: number,
    readonly k: number,
    readonly algorithm: ActiveKnnAlgorithm,
    readonly conversion: DistanceConversion,
    /** Distances as `computeKnn` returns them; may reorder `indices`. */
    private readonly toDistances: (indices: Int32Array, raw: Float32Array) => Float32Array
  ) {}

  /** Whether the buffers can still be used. */
  get usable(): boolean {
    return !this.destroyed && !isDeviceLost(this.device);
  }

  /** Whether shaders on `device` can read the buffers. */
  usableOn(device: GPUDevice): boolean {
    return this.usable && this.device === device;
  }

  /** The lists as `computeKnn` returns them: a readback, on the first call. */
  read(): Promise<KnnLists> {
    this.lists ??= this.readback().catch((err) => {
      this.lists = null;
      throw err;
    });
    return this.lists;
  }

  destroy(): void {
    this.destroyed = true;
    this.ids.destroy();
    this.distances.destroy();
  }

  private async readback(): Promise<KnnLists> {
    if (!this.usable) throw new Error('the neighbor lists on the GPU were lost');
    const { device, nRows, k, backend, algorithm } = this;
    const indices = new Int32Array(nRows * k);
    const raw = new Float32Array(nRows * k);
    const from = { ids: this.ids, distances: this.distances, n: nRows, width: k };
    await runGpuBatches(device, (create) => readLists(device, create, from, k, indices, raw));
    return { indices, distances: this.toDistances(indices, raw), nRows, k, backend, algorithm };
  }
}
