import { isWebGPUAvailable } from '../../src/index';
import type { KnnAlgorithm, UMAPBackend, UMAPMetric, UMAPOptions } from '../../src/index';
import { DemoModel, DIM, SMALL_LIMIT, type Command, type Snapshot } from './demo-model';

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
const algorithmSelect = $<HTMLSelectElement>('algorithm');
const initSelect = $<HTMLSelectElement>('init');
const restart = $<HTMLButtonElement>('restart');

const value = (key: keyof typeof controls) => Number(controls[key].value);
function showValues(): void {
  for (const key of Object.keys(controls) as Array<keyof typeof controls>) {
    $(`${key}-out`).textContent = controls[key].value;
  }
}

// ─── Model and loop ───────────────────────────────────────────────────────────

let local: DemoModel | null = null;
let worker: Worker | null = null;
let state: Snapshot | null = null;
let labels: Uint8Array = new Uint8Array(0);
let embedding: Float32Array | null = null;
let pending: UMAPOptions | undefined;
let busy = false;
let stalled = false;
let started = 0;
let finished = 0;
let updating = false;
let fps = 0;
let lastFrame = performance.now();

function initialization(): 'spectral' | 'random' {
  if (initSelect.value === 'auto')
    return Number(pointsSelect.value) >= 500_000 ? 'random' : 'spectral';
  return initSelect.value as 'spectral' | 'random';
}

function showError(err: unknown): void {
  busy = false;
  stalled = true;
  errorEl.textContent = err instanceof Error ? err.message : String(err);
  console.error(err);
}

function receive(result: Snapshot): void {
  busy = false;
  updating = false;
  finished = result.isFinished ? performance.now() : 0;
  state = result;
  if (result.labels) labels = result.labels;
  if (result.embedding) embedding = result.embedding;
}

function request(command: Command): void {
  busy = true;
  if (worker) {
    worker.postMessage(command);
  } else {
    const run = local!;
    run.run(command).then(
      (result) => {
        if (local === run) receive(result);
        else run.umap?.dispose();
      },
      (error) => {
        if (local === run) showError(error);
      }
    );
  }
}

function load(): void {
  // Terminating the old worker also cancels synchronous graph construction
  // or a large CPU fallback, without waiting for initialization to complete.
  worker?.terminate();
  worker = null;
  local?.umap?.dispose();
  local = null;
  state = null;
  pending = undefined;
  embedding = null;
  labels = new Uint8Array(0);
  view = null;
  stalled = false;
  started = performance.now();
  finished = 0;
  updating = false;
  errorEl.textContent = '';
  const n = Number(pointsSelect.value);
  const large = n > SMALL_LIMIT;
  $('hint').hidden = !large;
  try {
    if (large) {
      const current = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
      worker = current;
      current.onmessage = ({ data }: MessageEvent<Snapshot | { error: string }>) => {
        if (worker !== current) return;
        if ('error' in data) showError(data.error);
        else receive(data);
      };
      current.onerror = (event) => {
        if (worker === current) showError(event.message || 'Could not start the layout worker');
      };
    } else {
      local = new DemoModel();
    }
    request({
      type: 'load',
      n,
      options: {
        nNeighbors: value('nNeighbors'),
        // Avoid reserving 50 neighbors per point on large graphs.
        maxNeighbors: large ? undefined : Number(controls.nNeighbors.max),
        minDist: value('minDist'),
        repulsionStrength: value('repulsionStrength'),
        metric: metricSelect.value as UMAPMetric,
        backend: backendSelect.value as UMAPBackend,
        init: initialization(),
        knnAlgorithm: algorithmSelect.value as KnnAlgorithm,
        seed: 42,
      },
    });
  } catch (error) {
    showError(error);
  }
}

function setParams(changes: UMAPOptions): void {
  pending = { ...pending, ...changes };
}

function frame(now: number): void {
  fps = 0.9 * fps + 0.1 * (1000 / Math.max(1, now - lastFrame));
  lastFrame = now;
  if (state && !stalled && !busy && (!state.isFinished || pending)) {
    if (pending) {
      started = performance.now();
      finished = 0;
      updating = true;
    }
    request({ type: 'step', epochs: value('epochsPerFrame'), changes: pending });
    pending = undefined;
  }
  draw();
  showStatus();
  requestAnimationFrame(frame);
}

// ─── Drawing ──────────────────────────────────────────────────────────────────

/** Displayed bounds, eased toward the embedding's so the view doesn't jump. */
let view: [number, number, number, number] | null = null;

// Rasterize dense plots in one pass instead of constructing a million arcs.
// Pack colors in the platform's native byte order for a single write per point.
const colors = new Uint32Array(PALETTE.length);
const rgba = new Uint8Array(colors.buffer);
PALETTE.forEach((hex, i) => {
  const rgb = parseInt(hex.slice(1), 16);
  rgba.set([rgb >> 16, rgb >> 8, rgb, 210], 4 * i);
});
let pixels: ImageData | null = null;
let lastDrawn: Float32Array | null = null;

function draw(): void {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(canvas.clientWidth * dpr);
  const h = Math.round(canvas.clientHeight * dpr);
  if (!w || !h) return;
  const resized = canvas.width !== w || canvas.height !== h;
  if (resized) {
    canvas.width = w;
    canvas.height = h;
  }
  const emb = embedding;
  if (!resized && lastDrawn === emb && (!emb || labels.length > SMALL_LIMIT)) return;
  lastDrawn = emb;
  ctx.clearRect(0, 0, w, h);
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
  // A dense plot stops repainting after its final snapshot, so fit that
  // snapshot exactly even if only a few intermediate frames were displayed.
  view =
    view && !(labels.length > SMALL_LIMIT && state?.isFinished)
      ? (view.map((v, i) => v + 0.15 * (target[i] - v)) as typeof view)
      : target;
  const [vx0, vx1, vy0, vy1] = view;
  const pad = 24 * dpr;
  const scale = Math.min((w - 2 * pad) / (vx1 - vx0 || 1), (h - 2 * pad) / (vy1 - vy0 || 1));
  const ox = (w - scale * (vx1 - vx0)) / 2;
  const oy = (h - scale * (vy1 - vy0)) / 2;
  if (labels.length > SMALL_LIMIT) {
    if (!pixels || pixels.width !== w || pixels.height !== h) pixels = ctx.createImageData(w, h);
    const buffer = new Uint32Array(pixels.data.buffer);
    buffer.fill(0);
    for (let i = 0; i < labels.length; i++) {
      const x = Math.floor(ox + scale * (emb[2 * i] - vx0));
      const y = Math.floor(oy + scale * (emb[2 * i + 1] - vy0));
      if (x < 0 || x >= w || y < 0 || y >= h) continue;
      const offset = y * w + x;
      const color = colors[labels[i]];
      buffer[offset] = color;
      if (dpr > 1 && x + 1 < w && y + 1 < h) {
        buffer[offset + 1] = buffer[offset + w] = buffer[offset + w + 1] = color;
      }
    }
    ctx.putImageData(pixels, 0, 0);
    return;
  }
  pixels = null;
  const r = Math.max(1, 1.6 * dpr);

  ctx.globalAlpha = 0.75;
  for (let c = 0; c < PALETTE.length; c++) {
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

function showStatus(): void {
  const lines = [
    `WebGPU: ${isWebGPUAvailable() ? 'available' : 'not available'}`,
    `backend: ${backendSelect.value} → k-NN ${state?.knnBackend ?? '—'}, SGD ${state?.activeBackend ?? '—'}`,
  ];
  if (stalled) {
    lines.push('Run stopped. Re-initialize to retry.');
  } else if (!state || updating) {
    lines.push(
      `${updating ? 'Updating' : 'Preparing'} ${Number(pointsSelect.value).toLocaleString()} points (${initialization()})… ${Math.floor((performance.now() - started) / 1000)}s`
    );
  } else {
    lines.push(
      `epoch: ${state.epoch} / ${state.totalEpochs}${state.isFinished ? ' (done)' : ''}`,
      `points: ${labels.length.toLocaleString()} × ${DIM}D`,
      `${state.activeKnnAlgorithm} ${state.metric} k-NN, ${state.cachedNeighbors} cached`,
      `init (${initialization()}): ${state.initMs.toFixed(0)} ms`,
      `step + readback: ${state.stepMs.toFixed(1)} ms` +
        (state.slowRead ? ' (reading every 4 steps)' : ''),
      `run: ${(((finished || performance.now()) - started) / 1000).toFixed(1)} s · display: ${fps.toFixed(0)} fps`
    );
  }
  const text = lines.join('\n');
  if (statusEl.textContent === text) return;
  statusEl.textContent = text;
  statusEl.dataset.backend = state?.activeBackend ?? '';
  statusEl.dataset.knnBackend = state?.knnBackend ?? '';
  statusEl.dataset.knnMetric = state?.metric ?? '';
  statusEl.dataset.epoch = String(state?.epoch ?? 0);
}

// ─── Wiring ───────────────────────────────────────────────────────────────────

for (const key of ['nNeighbors', 'minDist', 'repulsionStrength'] as const) {
  controls[key].addEventListener('input', () => {
    showValues();
    // On large graphs, wait for release before triggering a wider search.
    if (!worker || key !== 'nNeighbors') setParams({ [key]: value(key) });
  });
}
controls.nNeighbors.addEventListener('change', () => {
  if (worker) setParams({ nNeighbors: value('nNeighbors') });
});
controls.epochsPerFrame.addEventListener('input', showValues);
backendSelect.addEventListener('change', () => {
  if (worker || stalled) load();
  else setParams({ backend: backendSelect.value as UMAPBackend });
});
metricSelect.addEventListener('change', () => {
  if (worker || stalled) load();
  else setParams({ metric: metricSelect.value as UMAPMetric });
});
for (const select of [initSelect, algorithmSelect]) select.addEventListener('change', load);
pointsSelect.addEventListener('change', () => {
  const url = new URL(location.href);
  url.searchParams.set('points', pointsSelect.value);
  history.replaceState(null, '', url);
  load();
});
restart.addEventListener('click', () => {
  if (stalled || !state) load();
  else setParams({ init: initialization() });
});

// For scripted checks of the page. Large fits expose a snapshot because
// the UMAP object itself stays in the worker.
(window as unknown as { demo: unknown }).demo = {
  get umap() {
    return local?.umap ?? state;
  },
  get embedding() {
    return embedding;
  },
};

const preset = new URLSearchParams(location.search).get('points');
if (preset && Array.from(pointsSelect.options).some((option) => option.value === preset)) {
  pointsSelect.value = preset;
}
showValues();
load();
requestAnimationFrame(frame);
