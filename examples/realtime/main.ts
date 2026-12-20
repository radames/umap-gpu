/**
 * Real-time UMAP demo: the layout is optimized a few epochs per animation
 * frame with `step()`, and slider changes re-lay out the current embedding
 * through `setParams()` without searching neighbors again (a metric change
 * searches again).
 *
 * Served by `npm run dev`; imports the library straight from src/.
 */
import { UMAP, isWebGPUAvailable } from '../../src/index';
import type { UMAPBackend, UMAPMetric } from '../../src/index';

/** The exact k-NN is searched once for this many neighbors; the slider stays below it. */
const MAX_NEIGHBORS = 50;
const DIM = 32;
const CLUSTERS = 10;
const PALETTE = [
  '#4e79a7',
  '#f28e2b',
  '#e15759',
  '#76b7b2',
  '#59a14f',
  '#edc948',
  '#b07aa1',
  '#ff9da7',
  '#9c755f',
  '#bab0ac',
];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('plot');
const ctx = canvas.getContext('2d')!;
const statusEl = $('status');
const errorEl = $('error');

// ─── Data ─────────────────────────────────────────────────────────────────────

function mulberry32(seed: number): () => number {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Gaussian blobs of different sizes in DIM dimensions, plus their labels. */
function makeData(n: number): { vectors: Float32Array[]; labels: Uint8Array } {
  const rng = mulberry32(7);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const centres = Array.from({ length: CLUSTERS }, () =>
    Float32Array.from({ length: DIM }, () => 12 * gauss())
  );
  const scales = Array.from({ length: CLUSTERS }, () => 0.6 + 1.4 * rng());
  const labels = new Uint8Array(n);
  const vectors = Array.from({ length: n }, (_, i) => {
    const c = Math.floor(rng() * CLUSTERS);
    labels[i] = c;
    return Float32Array.from(centres[c], (v) => v + scales[c] * gauss());
  });
  return { vectors, labels };
}

// ─── Controls ─────────────────────────────────────────────────────────────────

const controls = {
  nNeighbors: $<HTMLInputElement>('nNeighbors'),
  minDist: $<HTMLInputElement>('minDist'),
  repulsionStrength: $<HTMLInputElement>('repulsionStrength'),
  epochsPerFrame: $<HTMLInputElement>('epochsPerFrame'),
};
const backendSelect = $<HTMLSelectElement>('backend');
const metricSelect = $<HTMLSelectElement>('metric');
const pointsSelect = $<HTMLSelectElement>('points');

const value = (key: keyof typeof controls) => Number(controls[key].value);
function showValues(): void {
  for (const key of Object.keys(controls) as Array<keyof typeof controls>) {
    $(`${key}-out`).textContent = controls[key].value;
  }
}

// ─── Model and loop ───────────────────────────────────────────────────────────

let umap: UMAP | null = null;
let labels = new Uint8Array(0);
let embedding: Float32Array | null = null;
/** The step() + getEmbedding() of the current frame, if one is in flight. */
let inflight: Promise<void> | null = null;
let loading = false;
/** Set when a step failed; cleared by the next control change. */
let stalled = false;
let initMs = 0;
let frameMs = 0;
let fps = 0;
let lastFrame = performance.now();

function showError(err: unknown): void {
  errorEl.textContent = err instanceof Error ? err.message : String(err);
  console.error(err);
}

async function load(n: number): Promise<void> {
  loading = true;
  await inflight;
  errorEl.textContent = '';
  stalled = false;
  umap?.dispose();
  const { vectors, labels: l } = makeData(n);
  umap = new UMAP({
    nNeighbors: value('nNeighbors'),
    minDist: value('minDist'),
    repulsionStrength: value('repulsionStrength'),
    maxNeighbors: MAX_NEIGHBORS,
    metric: metricSelect.value as UMAPMetric,
    backend: backendSelect.value as UMAPBackend,
    seed: 42,
  });
  const t0 = performance.now();
  try {
    // Exact k-NN search, fuzzy graph and spectral initialisation; no epochs yet.
    await umap.initializeFit(vectors);
    labels = l;
    embedding = umap.embedding;
  } catch (err) {
    showError(err);
    stalled = true;
  }
  initMs = performance.now() - t0;
  loading = false;
}

function setParams(opts: Parameters<UMAP['setParams']>[0]): void {
  if (!umap) return;
  try {
    umap.setParams(opts);
    errorEl.textContent = '';
    stalled = false;
  } catch (err) {
    showError(err);
  }
}

const SLOW_READ_MS = 30;
const SLOW_READ_EVERY = 4;
let sinceRead = 0;
let readMs = 0;

async function advance(model: UMAP): Promise<void> {
  const t0 = performance.now();
  try {
    await model.step(value('epochsPerFrame'));
    // A GPU→CPU readback while the run is in progress. It costs a few
    // milliseconds in Chrome and Safari but about 100 ms in Firefox, so when
    // it is slow, read back only every few frames and keep stepping between.
    if (model.isFinished || ++sinceRead >= (readMs > SLOW_READ_MS ? SLOW_READ_EVERY : 1)) {
      sinceRead = 0;
      const t1 = performance.now();
      embedding = await model.getEmbedding();
      if (!model.isFinished) readMs = performance.now() - t1;
    }
  } catch (err) {
    showError(err);
    stalled = true;
  }
  frameMs = performance.now() - t0;
}

function frame(now: number): void {
  fps = 0.9 * fps + 0.1 * (1000 / Math.max(1, now - lastFrame));
  lastFrame = now;
  if (umap && !loading && !stalled && !inflight && !umap.isFinished) {
    inflight = advance(umap).finally(() => {
      inflight = null;
    });
  }
  draw();
  showStatus();
  requestAnimationFrame(frame);
}

// ─── Drawing ──────────────────────────────────────────────────────────────────

/** Displayed bounds, eased toward the embedding's so the view doesn't jump. */
let view: [number, number, number, number] | null = null;

function draw(): void {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(canvas.clientWidth * dpr);
  const h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.clearRect(0, 0, w, h);
  const emb = embedding;
  if (!emb || emb.length !== labels.length * 2) return;

  let x0 = Infinity,
    x1 = -Infinity,
    y0 = Infinity,
    y1 = -Infinity;
  for (let i = 0; i < emb.length; i += 2) {
    x0 = Math.min(x0, emb[i]);
    x1 = Math.max(x1, emb[i]);
    y0 = Math.min(y0, emb[i + 1]);
    y1 = Math.max(y1, emb[i + 1]);
  }
  const target: [number, number, number, number] = [x0, x1, y0, y1];
  view = view ? (view.map((v, i) => v + 0.15 * (target[i] - v)) as typeof view) : target;
  const [vx0, vx1, vy0, vy1] = view;
  const pad = 24 * dpr;
  const scale = Math.min((w - 2 * pad) / (vx1 - vx0 || 1), (h - 2 * pad) / (vy1 - vy0 || 1));
  const ox = (w - scale * (vx1 - vx0)) / 2;
  const oy = (h - scale * (vy1 - vy0)) / 2;
  const r = Math.max(1, 1.6 * dpr);

  ctx.globalAlpha = 0.75;
  for (let c = 0; c < CLUSTERS; c++) {
    ctx.fillStyle = PALETTE[c];
    ctx.beginPath();
    for (let i = 0; i < labels.length; i++) {
      if (labels[i] !== c) continue;
      const x = ox + scale * (emb[2 * i] - vx0);
      const y = oy + scale * (emb[2 * i + 1] - vy0);
      ctx.moveTo(x + r, y);
      ctx.arc(x, y, r, 0, 2 * Math.PI);
    }
    ctx.fill();
  }
}

/**
 * Where the k-NN search of the current model ran. Not part of the public API:
 * the demo reads the model's private stage cache to show it.
 */
function knnStage(): { metric: string; knn: { backend: string } } | null {
  type Stage = { metric: string; knn: { backend: string } };
  return (umap as unknown as { _knnStage?: Stage | null } | null)?._knnStage ?? null;
}
function knnBackend(): string {
  return knnStage()?.knn.backend ?? '—';
}

function showStatus(): void {
  const lines = [
    `WebGPU: ${isWebGPUAvailable() ? 'available' : 'not available'}`,
    `backend: ${backendSelect.value} → k-NN ${knnBackend()}, SGD ${umap?.activeBackend ?? '—'}`,
  ];
  if (loading) {
    lines.push('computing k-NN, graph and init…');
  } else if (umap) {
    lines.push(
      `epoch: ${umap.epoch} / ${umap.totalEpochs}${umap.isFinished ? ' (done)' : ''}`,
      `points: ${labels.length.toLocaleString()} × ${DIM}D (exact ${knnStage()?.metric ?? ''} k-NN, ${MAX_NEIGHBORS} neighbors)`,
      `init (k-NN + graph + spectral): ${initMs.toFixed(0)} ms`,
      `step + readback: ${frameMs.toFixed(1)} ms` +
        (readMs > SLOW_READ_MS ? ` (reading every ${SLOW_READ_EVERY} frames)` : ''),
      `display: ${fps.toFixed(0)} fps`
    );
  }
  statusEl.textContent = lines.join('\n');
  statusEl.dataset.backend = umap?.activeBackend ?? '';
  statusEl.dataset.knnBackend = knnBackend() === '—' ? '' : knnBackend();
  statusEl.dataset.knnMetric = knnStage()?.metric ?? '';
  statusEl.dataset.epoch = String(umap?.epoch ?? 0);
}

// ─── Wiring ───────────────────────────────────────────────────────────────────

for (const key of ['nNeighbors', 'minDist', 'repulsionStrength'] as const) {
  controls[key].addEventListener('input', () => {
    showValues();
    // Layout-only for minDist/repulsionStrength; nNeighbors also rebuilds the
    // graph from the cached k-NN. The next step() re-lays out from here.
    setParams({ [key]: value(key) });
  });
}
controls.epochsPerFrame.addEventListener('input', showValues);
backendSelect.addEventListener('change', () =>
  setParams({ backend: backendSelect.value as UMAPBackend })
);
// Searches the neighbors again (on the next step()), then re-lays out.
metricSelect.addEventListener('change', () =>
  setParams({ metric: metricSelect.value as UMAPMetric })
);
pointsSelect.addEventListener('change', () => void load(Number(pointsSelect.value)));
$('restart').addEventListener('click', () => setParams({ init: 'spectral' }));

// For scripted checks of the page.
(window as unknown as { demo: unknown }).demo = {
  get umap() {
    return umap;
  },
  get embedding() {
    return embedding;
  },
};

showValues();
void load(Number(pointsSelect.value));
requestAnimationFrame(frame);
