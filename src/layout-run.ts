import { CpuSgdRun } from './fallback/cpu-sgd.js';
import { GPUSgd } from './gpu/sgd.js';
import type { GPUSgdRun, SGDParams } from './gpu/sgd.js';
import { isWebGPUAvailable } from './gpu/device.js';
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
 * Below this the CPU optimizer costs at most a few milliseconds per animation
 * frame and avoids starting the GPU (device, buffers) and its per-frame
 * readback latency. Above it the CPU blocks the main thread for longer each
 * frame while the GPU stays around a millisecond. On the one machine measured
 * (`npm run bench:realtime`, Apple GPU, Node and headless Chrome) the GPU was
 * already level at 100 points and ahead from 250; the threshold is set higher
 * because GPUs with slower readback (discrete cards, other drivers) were not
 * measured. A heuristic: set `backend` explicitly when you know your target
 * hardware. See docs/guide/configuration.md for the numbers.
 *
 * @internal
 */
export const AUTO_GPU_MIN_POINTS = 512;

/** Resolve `'auto'` for a dataset of `n` points. @internal */
export function resolveBackend(backend: UMAPBackend, n: number): 'gpu' | 'cpu' {
  if (backend === 'cpu') return 'cpu';
  if (backend === 'gpu') return 'gpu';
  return isWebGPUAvailable() && n >= AUTO_GPU_MIN_POINTS ? 'gpu' : 'cpu';
}

/** Everything a layout run needs. @internal */
export interface LayoutRunConfig {
  /** Pruned symmetric graph. */
  graph: FuzzyGraph;
  epochsPerSample: Float64Array;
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
    const empty = config.nEpochs === 0 || config.graph.rows.length === 0;
    if (!empty && resolveBackend(config.backend, config.nVertices) === 'gpu') {
      try {
        if (config.backend === 'gpu' && !isWebGPUAvailable()) {
          throw new Error('WebGPU is not available (navigator.gpu is missing)');
        }
        const sgd = new GPUSgd();
        await sgd.init();
        run.gpu = await sgd.begin(
          initial,
          config.graph.rows,
          config.graph.cols,
          config.epochsPerSample,
          config.nVertices,
          config.nComponents,
          config.nEpochs,
          config.params,
          config.rng
        );
        run.activeBackend = 'gpu';
        if (config.backend === 'auto') run.fallback = { ...config, initial };
      } catch (err) {
        if (config.backend === 'gpu') {
          throw new Error(`UMAP: backend 'gpu' was requested but WebGPU failed: ${describe(err)}`);
        }
        console.warn('WebGPU SGD failed, falling back to CPU:', err);
      }
    }
    if (!run.gpu) run.cpu = LayoutRun.makeCpuRun(config, initial);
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
        this.recover(err);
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
        this.recover(err);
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

  private recover(err: unknown): void {
    if (this.ended || !this.fallback || !this.gpu) throw err;
    console.warn('WebGPU SGD failed mid-run, continuing on the CPU:', err);
    const done = this.gpu.epoch;
    this.gpu.end();
    this.gpu = null;
    this.cpu = LayoutRun.makeCpuRun(this.fallback, this.fallback.initial);
    this.activeBackend = 'cpu';
    this.fallback = null;
    this.cpu.runEpochs(done);
  }

  private static makeCpuRun(config: LayoutRunConfig, embedding: Float32Array): CpuSgdRun {
    const { graph, epochsPerSample, nVertices, nComponents, nEpochs, params, rng } = config;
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

function describe(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}
