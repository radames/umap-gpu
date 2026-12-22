import { CpuSgdRun } from './fallback/cpu-sgd.js';
import { GPUSgd } from './gpu/sgd.js';
import type { GPUSgdRun, SGDParams } from './gpu/sgd.js';
import { fallBackToCpu, isWebGPUAvailable } from './gpu/device.js';
import type { GpuEdges, GpuGraph } from './gpu/fuzzy-graph.js';
import type { FuzzyGraph } from './fuzzy-set.js';

/**
 * Where the k-NN search and the SGD optimization run:
 * - `'auto'` (default) picks the GPU for each stage when WebGPU is available
 *   and the work is large enough to pay for it (k-NN: about 50 million
 *   multiply-adds, e.g. 2,000 points of 32 dimensions; SGD: 512 points), and
 *   falls back to the CPU, with a console warning, if the GPU fails or the
 *   data does not fit its buffer limits;
 * - `'gpu'` requires WebGPU for both stages and throws if it can't be used;
 * - `'cpu'` never touches the GPU.
 */
export type UMAPBackend = 'auto' | 'gpu' | 'cpu';

/**
 * Smallest dataset for which `backend: 'auto'` uses the GPU.
 *
 * @internal
 */
export const AUTO_GPU_MIN_POINTS = 512;

/** Resolve `'auto'` for a dataset of `n` points. @internal */
export function resolveBackend(backend: UMAPBackend, n: number): 'gpu' | 'cpu' {
  if (backend !== 'auto') return backend;
  return isWebGPUAvailable() && n >= AUTO_GPU_MIN_POINTS ? 'gpu' : 'cpu';
}

/** The edges of a layout run and how often each is sampled. @internal */
export interface EdgeSchedule {
  /** Pruned graph, symmetric to the bit. */
  graph: FuzzyGraph;
  epochsPerSample: Float64Array;
}

/** Everything a layout run needs. @internal */
export type LayoutRunConfig = LayoutRunOptions & (EdgeSchedule | GpuSchedule);

/** Edges on the GPU, for a run there. @internal */
interface GpuSchedule {
  /** Unpruned graph with at least one edge; must outlive the run. */
  gpuGraph: GpuGraph;
  /** Prune the edges with less than `1 / pruneEpochs` of the largest weight. */
  pruneEpochs: number;
  /** The same edges for the CPU, called only if the GPU fails. */
  cpuEdges: () => Promise<EdgeSchedule>;
}

interface LayoutRunOptions {
  /** Starting positions; copied, never mutated. */
  initial: Float32Array;
  nVertices: number;
  nComponents: number;
  nEpochs: number;
  params: SGDParams;
  rng: () => number;
  backend: UMAPBackend;
}

/**
 * One SGD optimization of the training embedding, on either backend, that can
 * be advanced a few epochs at a time. Owns the GPU buffers of a GPU run until
 * `end()`.
 *
 * Under `backend: 'auto'`, a GPU failure (at start or mid-run) switches the run
 * to the CPU: it restarts from the initial positions and catches up to the
 * current epoch, with a console warning.
 *
 * @internal
 */
export class LayoutRun {
  private cpu: CpuSgdRun | null = null;
  private gpu: GPUSgdRun | null = null;
  private ended = false;
  private fallback: LayoutRunConfig | null = null;
  private finalEpoch = 0;
  private activeBackend: 'cpu' | 'gpu' = 'cpu';

  private constructor(readonly nEpochs: number) {}

  /**
   * Start a run on the backend `config.backend` resolves to. Rejects if
   * `backend` is `'gpu'` and WebGPU can't be initialised.
   */
  static async start(config: LayoutRunConfig): Promise<LayoutRun> {
    const run = new LayoutRun(config.nEpochs);
    const initial = config.initial.slice();
    // Nothing to optimize: no need for the GPU (nor its per-edge seeds).
    const empty = config.nEpochs === 0 || ('graph' in config && config.graph.rows.length === 0);
    if (!empty && resolveBackend(config.backend, config.nVertices) === 'gpu') {
      try {
        if (config.backend === 'gpu' && !isWebGPUAvailable()) {
          throw new Error('WebGPU is not available (navigator.gpu is missing)');
        }
        const sgd = new GPUSgd();
        await sgd.init();
        run.gpu = await LayoutRun.beginGpu(sgd, config, initial);
        run.activeBackend = 'gpu';
        if (config.backend === 'auto') run.fallback = { ...config, initial };
      } catch (err) {
        fallBackToCpu(err, config.backend, 'SGD');
      }
    }
    if (!run.gpu) run.cpu = await LayoutRun.makeCpuRun(config, initial);
    return run;
  }

  /** The backend actually running the optimization. */
  get backend(): 'gpu' | 'cpu' {
    return this.activeBackend;
  }

  get epoch(): number {
    return this.gpu?.epoch ?? this.cpu?.epoch ?? this.finalEpoch;
  }

  /** True until all epochs ran or `end()` was called. */
  get live(): boolean {
    return !this.ended && this.epoch < this.nEpochs;
  }

  get isEnded(): boolean {
    return this.ended;
  }

  /**
   * Run up to `count` more epochs. On the CPU, `onEpoch` is called after each
   * epoch and returning `false` stops early; the GPU path submits the epochs
   * without waiting for them (see `GPUSgdRun.runEpochs`). Returns the number of
   * epochs run.
   */
  async runEpochs(
    count: number,
    onEpoch?: (epoch: number, nEpochs: number) => unknown
  ): Promise<number> {
    this.assertLive();
    if (this.gpu) {
      try {
        return await this.gpu.runEpochs(count);
      } catch (err) {
        await this.recover(err);
      }
    }
    return this.cpu!.runEpochs(count, onEpoch);
  }

  /**
   * Current positions as a new array. On the GPU this is a readback (a buffer
   * copy plus `mapAsync`); on the CPU, a copy.
   */
  async read(): Promise<Float32Array> {
    this.assertLive(true);
    if (this.gpu) {
      try {
        return await this.gpu.read();
      } catch (err) {
        await this.recover(err);
      }
    }
    return this.cpu!.headEmbedding.slice();
  }

  /** Retain only progress and backend metadata in the model after fitting. */
  end(): void {
    if (this.ended) return;
    this.finalEpoch = this.epoch;
    this.ended = true;
    this.gpu?.end();
    this.gpu = null;
    this.cpu = null;
    this.fallback = null;
  }

  private async recover(err: unknown): Promise<void> {
    if (this.ended || !this.fallback || !this.gpu) throw err;
    console.warn('WebGPU SGD failed mid-run, continuing on the CPU:', err);
    const { fallback } = this;
    const done = this.gpu.epoch;
    const cpu = await LayoutRun.makeCpuRun(fallback, fallback.initial);
    // end() may have been called while the edges were computed.
    this.assertLive(true);
    this.gpu.end();
    this.gpu = null;
    this.cpu = cpu;
    this.activeBackend = 'cpu';
    this.fallback = null;
    this.cpu.runEpochs(done);
  }

  private static async beginGpu(
    sgd: GPUSgd,
    config: LayoutRunConfig,
    initial: Float32Array
  ): Promise<GPUSgdRun> {
    const { nVertices, nComponents, nEpochs, params, rng } = config;
    let head: Uint32Array = new Uint32Array(0);
    let tail = head;
    let epochsPerSample: Float64Array = new Float64Array(0);
    let edges: GpuEdges | undefined;
    if ('graph' in config) {
      ({ rows: head, cols: tail } = config.graph);
      epochsPerSample = config.epochsPerSample;
    } else {
      edges = await config.gpuGraph.schedule(
        nEpochs,
        config.pruneEpochs,
        params.negativeSampleRate,
        Math.floor(rng() * 2 ** 32)
      );
    }
    try {
      return await sgd.begin(
        initial,
        head,
        tail,
        epochsPerSample,
        nVertices,
        nComponents,
        nEpochs,
        params,
        rng,
        edges,
        true
      );
    } catch (err) {
      for (const buffer of edges?.owned ?? []) buffer.destroy();
      throw err;
    }
  }

  private static async makeCpuRun(
    config: LayoutRunConfig,
    embedding: Float32Array
  ): Promise<CpuSgdRun> {
    const { nVertices, nComponents, nEpochs, params, rng } = config;
    const { graph, epochsPerSample } = 'graph' in config ? config : await config.cpuEdges();
    return new CpuSgdRun(
      embedding,
      embedding,
      graph.rows,
      graph.cols,
      epochsPerSample,
      nVertices,
      nComponents,
      nEpochs,
      params,
      true,
      rng
    );
  }

  private assertLive(allowFinished = false): void {
    if (this.ended) throw new Error('UMAP: this layout run has ended');
    if (!allowFinished && this.epoch >= this.nEpochs) {
      throw new Error('UMAP: this layout run has already finished');
    }
  }
}
