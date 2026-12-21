import { UMAP } from '../../src/index';
import type { UMAPOptions } from '../../src/index';
import { makeRng } from '../../src/rng';

export const DIM = 32;
export const SMALL_LIMIT = 10_000;
const CLUSTERS = 10;

export type Command =
  | { type: 'load'; n: number; options: UMAPOptions }
  | { type: 'step'; epochs: number; changes?: UMAPOptions };

/** Seeded Gaussian clusters. A flat matrix avoids a million individual arrays. */
function makeData(n: number) {
  const rng = makeRng(7);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const centres = Array.from({ length: CLUSTERS }, () =>
    Float32Array.from({ length: DIM }, () => 12 * gauss())
  );
  const scales = Array.from({ length: CLUSTERS }, () => 0.6 + 1.4 * rng());
  const labels = new Uint8Array(n);
  const data = new Float32Array(n * DIM);
  for (let i = 0; i < n; i++) {
    const c = Math.floor(rng() * CLUSTERS);
    labels[i] = c;
    for (let d = 0; d < DIM; d++) data[i * DIM + d] = centres[c][d] + scales[c] * gauss();
  }
  return { data, labels };
}

/** The same model loop runs locally for small examples and in a worker for large fits. */
export class DemoModel {
  umap: UMAP | null = null;
  private sinceRead = 0;
  private readMs = 0;
  private initMs = 0;

  async run(command: Command) {
    let labels: Uint8Array | undefined;
    let embedding: Float32Array | null = null;
    let stepMs = 0;
    if (command.type === 'load') {
      const rows = makeData(command.n);
      labels = rows.labels;
      this.umap = new UMAP(command.options);
      const start = performance.now();
      await this.umap.initializeFit({ data: rows.data, dim: DIM });
      this.initMs = performance.now() - start;
      embedding = this.umap.embedding;
    } else {
      const model = this.umap!;
      if (command.changes) model.setParams(command.changes);
      const start = performance.now();
      await model.step(command.epochs);
      // Reduce readback frequency on devices with slow mapping.
      if (model.isFinished || ++this.sinceRead >= (this.readMs > 30 ? 4 : 1)) {
        this.sinceRead = 0;
        const t = performance.now();
        embedding = await model.getEmbedding();
        if (!model.isFinished) this.readMs = performance.now() - t;
      }
      stepMs = performance.now() - start;
    }
    const model = this.umap!;
    // Private stage cache used only for diagnostics in this demo.
    type Stage = { metric: string; k: number; knn: { backend: string } };
    const stage = (model as unknown as { _knnStage: Stage })._knnStage;
    return {
      labels,
      embedding,
      stepMs,
      initMs: this.initMs,
      slowRead: this.readMs > 30,
      epoch: model.epoch,
      totalEpochs: model.totalEpochs,
      isFinished: model.isFinished,
      activeBackend: model.activeBackend,
      activeKnnAlgorithm: model.activeKnnAlgorithm,
      knnBackend: stage.knn.backend,
      metric: stage.metric,
      cachedNeighbors: stage.k,
    };
  }
}

export type Snapshot = Awaited<ReturnType<DemoModel['run']>>;
