# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Development
npm test              # Run all Vitest tests
npm run build         # Bundle with Vite + emit TypeScript declarations (dist/)
npm run docs:dev      # Local VitePress docs server
npm run dev           # Real-time demo (examples/realtime/) on the Vite dev server
npm run format        # Prettier over the whole repo (format:check to verify only)

# Run a single test file
npx vitest run src/__tests__/umap-output.test.ts

# Release to npm: publishing is CI-only (GitHub Release → Actions OIDC trusted
# publishing). Do NOT run `npm publish` locally — auth is CI-only and it bypasses
# the pipeline. Cut a release (the tag drives the version):
gh release create vX.Y.Z --repo radames/umap-gpu --target main --title vX.Y.Z --notes "..."
# Do NOT bump package.json to the tag: it stays at 0.0.0, and `npm version <tag>`
# in the workflow fails with "Version not changed" if they already match.
# Then check: gh run list --repo radames/umap-gpu --workflow=publish.yml --limit 1
```

## Architecture

`@radames/umap-gpu` (a fork of `Achuttarsing/umap-gpu`; `origin` is the fork, never push or open PRs upstream) is a TypeScript library implementing UMAP dimensionality reduction. The pipeline has these stages:

1. **k-NN** (`src/knn.ts`) — exact search or NN-descent under the `metric` option (`'euclidean'` default, `'cosine'`, `'correlation'`, `'manhattan'`; umap-learn's definitions, `src/metric.ts`). Exact search costs O(n² · dim). `computeKnn()` resolves `backend` by work (`knnWork`: n(n−1)/2 · dim for a fit, m · n · dim for `transform()`; `'auto'` uses the GPU from `AUTO_GPU_KNN_MIN_WORK`, separately from the SGD's 512-point rule), falls back to the CPU under `'auto'` when the GPU throws (limits, float32 overflow guard, device errors) and rethrows under `'gpu'`. Output is row-major `Int32Array` indices + `Float32Array` distances; each row starts with the point itself at distance 0 (`nNeighbors` counts self, as in umap-learn), then the others sorted by (distance, index), so the first `k` columns of a wider exact search are the exact search for `k`.
   - **NN-descent** (`src/nn-descent.ts`, `src/gpu/nn-descent.ts`, `shaders/nn-descent.wgsl`) uses a shared randomized kd-tree forest, then expands two-hop neighbors using double-buffered lists with a high bit marking new links. `knnAlgorithm` defaults to `'auto'`. See `useDescent` for thresholds. `transform()` always searches exactly.
   - **Exact GPU** (`src/gpu/knn.ts`, `shaders/knn.wgsl`) — one invocation per query keeps a sorted list in the output buffers; training rows are scanned in ~1 MiB tiles in ascending order (the tie rule depends on it), dispatches are split by a work budget. Input and output buffers are streamed in batches. `runGpuBatches` keeps error scopes synchronous, checks cancellation and drains long queues. All buffers are released after search. Squared distances accumulate in float32. The k-NN pipeline is cached per device in `device.ts` like the SGD ones; `getGPUDevice` requests the adapter's `maxStorageBufferBindingSize` / `maxBufferSize`.
   - **Exact CPU** (`src/fallback/cpu-knn.ts`) — same convention, float64 accumulation, each pair computed once, yields (and checks the abort signal) about every 50 ms.
   - Data is held as float32 (as umap-learn's `check_array`); input beyond the float32 range is rejected by `src/input.ts`.
   - **Metrics** — the searches have two distance loops (`KnnKernel`): squared Euclidean and Manhattan (`override MANHATTAN` in `knn.wgsl`, one pipeline per kernel per device; `kernel` argument of `cpuKnn`). Cosine and correlation run through the squared-Euclidean loop on unit rows (`angularRows`: centred for correlation, normalised in float64, stored float32, built per search, padded to the backend's alignment): `1 − cos = |x̂ − ŷ|² / 2`. A zero-norm row (zero vector, constant row under correlation) becomes the unit vector of an extra column, giving umap-learn's 0 between two of them and 1 to anything else. `kernelToDistance` converts (sqrt / identity / halve). The float32 overflow guard is per metric (none for the unit rows).

2. **Fuzzy simplicial set** (`src/fuzzy-set.ts`) — converts the k-NN graph into a weighted edge list (COO format: `rows`, `cols`, `vals` arrays, sorted by row then column) representing the fuzzy topological structure. `src/umap.ts` then prunes edges below `max / nEpochs` and derives `epochsPerSample`.

3. **Spectral initialization** (`src/spectral-init.ts`) — umap-learn's `spectral_layout`: eigenvectors of the normalized Laplacian (dense Jacobi up to 200 vertices, Chebyshev-filtered subspace iteration above), `multi_component_layout` for disconnected graphs (its `component_layout` uses the input metric between component centroids, `metricDistance`), then noise + per-axis rescale to `[0, 10]`; falls back to a uniform random box when the eigensolver fails.

4. **SGD optimization** — two implementations, both resumable a few epochs at a time:
   - **GPU path** (`src/gpu/sgd.ts`, `src/gpu/shaders/`) — `GPUSgd.begin()` returns a `GPUSgdRun` that owns the run's buffers and batches pairs of WebGPU compute dispatches for up to ten epochs at a time: `sgd.wgsl` accumulates gradients into an `atomic<i32>` forces buffer (fixed point, `FORCE_SCALE`), then `apply-forces.wgsl` applies them to the embedding scaled by the epoch's learning rate. Both dispatches are in the same pass to guarantee ordering. `runEpochs(n)` submits without waiting (Firefox takes ~100 ms per `onSubmittedWorkDone`) and awaits it only every `MAX_UNAWAITED_EPOCHS` submitted epochs, counted across calls, `read()` is the readback, `end()` destroys every buffer. `src/gpu/device.ts` caches the device and the compiled pipelines per device (cleared on device loss).
   - **CPU fallback** (`src/fallback/cpu-sgd.ts`) — `CpuSgdRun`, a plain TypeScript port of umap-learn's sequential `optimize_layout_euclidean`, used for `backend: 'cpu'`, under `'auto'` below `AUTO_GPU_MIN_POINTS` (512) or without WebGPU, and when the GPU fails under `'auto'`. `transform()` always uses it (`cpuSgdTransform`, training points fixed).
   - `src/layout-run.ts` — `LayoutRun` wraps either one behind a single resumable interface and resolves the `backend` option.

**Entry point**: `src/index.ts` re-exports from `src/umap.ts`. The public API is `fit()` (functional) and `UMAP` (stateful class with `fit()` / `transform()` / `fit_transform()`, plus `setParams()` / `initializeFit()` / `step()` / `getEmbedding()` for real-time use).

**Stage cache** (`UMAP` in `src/umap.ts`): the class keeps three stage records — k-NN (a float32 copy of the data as given, which `transform()` searches, the `metric`, and neighbor lists computed at `max(nNeighbors, maxNeighbors)` clamped to n − 1; no GPU resources; valid for the same metric and algorithm setting, plus the same seed for approximate search, independent of `backend`; cosine/correlation unit rows are rebuilt for each search, `transform()` included, rather than stored), fuzzy graph (unpruned, built from the first `nNeighbors` columns), and layout (pruned graph, initial positions, `LayoutRun`). Validity is checked lazily by comparing each stage's inputs with the current params, so `setParams()` is synchronous and only the next `step()` / `initializeFit()` rebuilds what is stale. New stages are built locally and committed only on success, so a failed or aborted fit leaves the previous model usable. Model operations are serialized through a promise queue (`_exclusive`). `fit()` loops over the same `LayoutRun` as `step()`, so a seeded fit equals a seeded step loop bit for bit on each backend.

**Demo**: `examples/realtime/` is served by `npm run dev` (`vite.config.ts` switches root in serve mode); it is not part of the library build or the npm package. **Pages**: `.github/workflows/pages.yml` (push to `main` / manual) deploys one artifact to https://radames.github.io/umap-gpu/ — the VitePress docs (`base: '/umap-gpu/'`) at the root plus the demo at `/demo/`, built by `npm run demo:build` (`vite build --mode demo`, base `/umap-gpu/demo/`, output `docs/.vitepress/dist/demo/`; run it after `docs:build`, which empties that directory). `npx vitepress preview docs` serves the whole site under the base locally. `npm run bench:realtime` measures the CPU/GPU crossover behind `AUTO_GPU_MIN_POINTS`; `examples/realtime/knn-bench.html` (dev server only, not in the demo build) times the k-NN on each backend, behind `AUTO_GPU_KNN_MIN_WORK`.

**Algorithm parity**: the reference is umap-learn **0.6.1** with its default (compatibility) layout, i.e. the 0.5.x algorithm. `src/__tests__/umap-learn-parity.test.ts` checks the deterministic stages (σ/ρ, membership strengths, union/intersection/mix, pruning, `epochsPerSample`, `findAB`, spectral layout) against `src/__tests__/fixtures/umap-learn-parity.json`, generated by `scripts/gen-fixtures.py` from umap-learn itself (run it in a throwaway venv; the repo has no Python dependencies). Embeddings are compared by trustworthiness / k-NN preservation, never by coordinates. Known, deliberate differences:

- The browser uses different NN-descent initialization and candidates from PyNNDescent and keeps exact search longer on GPU. Above 1,024 components spectral initialization uses shuffled grid centers. Ties are broken by index. The GPU accumulates squared distances in float32, so it can swap near-equal neighbors relative to the CPU (float64).
- Cosine and correlation distances come from float32 unit rows: about 1e-7 absolute error, so the distances of a zero-norm row to the other rows are 1 ± ~1e-7 and their order is rounding, not index (umap-learn: exactly 1, index order). Distances near 2 are rechecked against the original rows and neighbors at angular distance 2 are excluded from the graph.
- `component_layout` centroids are float64 means (numpy: float32 means of float32 data); the angular metrics amplify that to a few 1e-6 relative in the meta-layout.

- The GPU SGD path keeps a Jacobi (accumulate-then-apply) update: all edges of an epoch read the same positions. Sampling schedule, negative-sample accrual, gradients, clipping and the learning-rate schedule are umap-learn's. The CPU path is the sequential per-edge update.
- Eigenvectors come from our own solvers instead of ARPACK, with a deterministic sign per vector and a random basis for degenerate eigenspaces; the layout matches umap-learn up to sign.
- `transform()` places a point with no non-zero neighbor weight at the training-embedding centre (umap-learn produces NaN), and `negativeSampleRate: 0` disables repulsion (umap-learn divides by zero).
- Values are computed in float32 where numba does (`Math.fround`); numba `fastmath` leaves ulp-level differences, which the fixture tolerances document.

## Testing

- Metrics: `metric-knn.test.ts` (CPU search per metric against a float64 `metricDistance` reference), `knn-gpu.test.ts` (`metrics`: GPU vs CPU, tiling, overflow guard, fallback), `metric-umap.test.ts` (class: validation, invalidation, `transform()`, quality), and the `metrics` / `degenerate` / `componentLayout` fixture sections in `umap-learn-parity.test.ts` (from umap-learn's own distance functions and its small-data path).
- The k-NN stage is real in every test (CPU without `navigator.gpu`). To assert on searches, wrap it in a spy: `vi.mock('../knn', async (importOriginal) => ({ ...mod, computeKnn: vi.fn(mod.computeKnn) }))` (see `realtime.test.ts`).
- `src/__tests__/setup-webgpu.ts` installs WebGPU constants globally and sets `globalThis.__webGPUAvailable`. GPU-specific tests use `describe.skipIf(!globalThis.__webGPUAvailable)`.
- **Important**: the setup file deliberately does NOT install `navigator.gpu` globally — only GPU-specific test files do that in their own `beforeAll`, so non-GPU tests don't accidentally take the GPU code path.

## Build output

`npm run build` runs `vite build` (bundles `src/index.ts` → `dist/index.js`; the package has no runtime dependencies) then `tsc` (emits per-file `.d.ts` declarations). The published `types` entry is `dist/index.d.ts`, which `tsc` emits. API Extractor's rollup `dist/umap-gpu.d.ts` is docs-only: `docs:generate` produces it and the docs workflow copies it to `api.txt`. Nothing in the package points at it.

- Relative imports in `src/` (outside `__tests__`) use `.js` extensions (`'./umap.js'`) so the emitted declarations resolve under `moduleResolution: node16`/`nodenext` in consumer projects.
- `stripInternal` is on: mark exported helpers whose signatures use WebGPU types (e.g. `getGPUDevice`) `@internal`, so the published declarations don't require `@webgpu/types`.
