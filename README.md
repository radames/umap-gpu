# @radames/umap-gpu

UMAP dimensionality reduction with exact and approximate nearest-neighbor search, WebGPU optimization and a CPU fallback.

UMAP in the browser. The layout runs on WebGPU, and you can step it frame by frame for real-time use. [Live demo](https://radames.github.io/umap-gpu/demo/).

[![100,000 points separating into clusters as UMAP runs](https://raw.githubusercontent.com/radames/umap-gpu/main/docs/demo.gif)](https://radames.github.io/umap-gpu/demo/)

## Why GPU?

WebGPU can compare many vectors at once and update millions of graph edges in parallel. The library uses exact neighbor search for smaller datasets and approximate NN-descent for large training sets. Both run on WebGPU or the CPU, with no runtime dependencies. `transform()` always searches exactly.

The default layout follows [umap-learn](https://github.com/lmcinnes/umap) 0.6.1's compatibility pipeline. Tests compare the fuzzy graph, spectral initialization and sampling schedule against Python fixtures. The CPU applies updates sequentially. WebGPU accumulates updates for a whole epoch before moving points, so compare embedding quality rather than coordinates.

This package is a fork of [umap-gpu](https://github.com/Achuttarsing/umap-gpu) by Adrien Chuttarsing. It adds the umap-learn pipeline, browser-native neighbor searches, input validation, published TypeScript declarations and a real-time API.

## Large datasets

```ts
import { UMAP } from '@radames/umap-gpu';

const model = new UMAP({ nNeighbors: 15, seed: 23 });
const embedding = await model.fit_transform({ data: flatFloat32Array, dim: 32 });
console.log(model.activeKnnAlgorithm, model.activeBackend);
model.dispose(); // releases the training cache and keeps the embedding
```

- With 15 neighbors, `knnAlgorithm: 'auto'` switches to approximate search at 65,536 points on WebGPU and 4,096 on the CPU. Use `'exact'` to keep the previous all-pairs behavior or `'nn-descent'` to request approximation sooner.
- Keep `maxNeighbors` small. Graph and optimizer memory grow with the number of neighbors. A flat input avoids per-point objects. For a responsive UI, run large fits in a Web Worker: graph construction is synchronous, and spectral initialization also runs on the CPU.
- `init: 'random'` skips the spectral solver and changes the starting layout. Keep the default `'spectral'` for closer agreement with Python.

See [nearest neighbors and memory limits](https://radames.github.io/umap-gpu/guide/configuration#nearest-neighbors) for the tradeoffs.

## Install

```bash
# npm
npm install @radames/umap-gpu

# Bun
bun add @radames/umap-gpu

# pnpm
pnpm add @radames/umap-gpu
```

## Quick start

```ts
import { fit } from '@radames/umap-gpu';

const vectors = [
  [0.1, 0.4, 0.9, ...],  // high-dimensional points
  [0.2, 0.3, 0.8, ...],
  // ...
];

const embedding = await fit(vectors);
// Float32Array — embedding[i*2], embedding[i*2+1] are the 2D coords of point i
```

## Train once, project many times

Use the `UMAP` class to embed a training set and later project new points into the same space without retraining.

```ts
import { UMAP } from '@radames/umap-gpu';

const umap = new UMAP({ nNeighbors: 15, minDist: 0.1 });

// Train
await umap.fit(trainVectors);
console.log(umap.embedding); // Float32Array [nTrain × 2]

// Project new points (training embedding stays fixed)
const projected = await umap.transform(newVectors);
// Float32Array [nNew × 2]

// Drop the cached training data and graph when you no longer need transform()
umap.dispose();
```

## Real-time layouts

For small datasets you can animate the layout as it optimizes and re-lay it out instantly when a parameter changes. The model caches its k-NN search, fuzzy graph and layout, and `setParams()` recomputes only what depends on the change:

```ts
const umap = new UMAP({ nNeighbors: 15, maxNeighbors: 50 }); // k-NN searched once, for up to 50 neighbors
await umap.initializeFit(vectors); // k-NN + graph + initial positions, no epochs yet

async function frame() {
  if (!umap.isFinished) {
    await umap.step(5); // advance 5 epochs
    draw(await umap.getEmbedding()); // read positions back (a GPU readback on the GPU path)
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

slider.oninput = () => umap.setParams({ minDist: +slider.value }); // re-layout from the current positions
```

When the data itself changes a little between calls (same items, same order), start from the previous neighbors and positions with `initializeFit(newVectors, { neighbors: 'refine', init: 'previous' })`. See [re-fitting data that changes](https://radames.github.io/umap-gpu/guide/configuration#re-fitting-data-that-changes).

`fit()` / `fit_transform()` accept `{ onProgress, signal }`: aborting the signal rejects and keeps the previous model; a progress callback returning `false` stops early and keeps the partial result. `init` (`'spectral'`, `'random'` or your own positions) and `backend` (`'auto'`, `'gpu'`, `'cpu'`) are options too. Try the [live demo](https://radames.github.io/umap-gpu/demo/), or run `npm run dev` to serve it from `examples/realtime/`.

## Input formats

`fit()`, `transform()` and `fit_transform()` accept any of:

```ts
await fit(vectors); // number[][]
await fit(vectors.map((v) => new Float32Array(v))); // Float32Array[]
await fit({ data: flat, dim: 128 }); // one flat row-major Float32Array, no per-row copies
```

Input is validated before any work starts: empty input, rows of different lengths, `NaN`/`Infinity` values or values beyond the float32 range (data is processed as float32), and a `transform()` dimensionality that differs from the training data all throw a descriptive error. As in umap-learn, `nNeighbors` counts the point itself; with `n <= nNeighbors` points it is clamped to `n - 1`. `fit()` needs at least 2 points.

## Options

```ts
const umap = new UMAP({
  nComponents: 2, // output dimensions          (default: 2)
  nNeighbors: 15, // neighborhood size, counting the point itself (default: 15)
  maxNeighbors: 50, // neighbors the k-NN search computes, for setParams() (default: nNeighbors)
  metric: 'euclidean', // input distance: 'euclidean' | 'cosine' | 'correlation' | 'manhattan' (default: 'euclidean')
  knnAlgorithm: 'auto', // 'auto' | 'exact' | 'nn-descent' (training only)
  nEpochs: 500, // SGD iterations             (default: auto — 500 for <=10k points, 200 otherwise)
  minDist: 0.1, // min distance in embedding  (default: 0.1)
  spread: 1.0, // scale of the embedding     (default: 1.0)
  learningRate: 1.0, // initial SGD step size, decays linearly (default: 1.0)
  repulsionStrength: 1.0, // weight of negative samples (default: 1.0)
  negativeSampleRate: 5, // negative samples per positive sample (default: 5)
  localConnectivity: 1.0, // neighbors assumed fully connected (default: 1.0)
  setOpMixRatio: 1.0, // 1 = fuzzy union, 0 = fuzzy intersection (default: 1.0)
  init: 'spectral', // 'spectral' | 'random' | Float32Array of positions (default: 'spectral')
  backend: 'auto', // k-NN and SGD: 'auto' (GPU when worthwhile) | 'gpu' | 'cpu' (default: 'auto')
  seed: 42, // RNG seed for reproducibility (default: none → Math.random)
  debug: false, // console.time() per pipeline stage (default: false)
});

// Same options work with the functional API
const embedding = await fit(vectors, { nNeighbors: 15, minDist: 0.05 });
```

`metric` sets the distance between input points, with umap-learn's definitions; the embedding itself is always Euclidean. Use `'cosine'` when only the direction of a vector matters (text and image embeddings), `'correlation'` when each row's offset and scale should also be ignored, and `'manhattan'` for sums of per-feature differences such as counts. All four run on both backends.

## Check GPU availability

```ts
import { isWebGPUAvailable } from '@radames/umap-gpu';

console.log(isWebGPUAvailable()); // true → GPU path available, false → CPU fallback

const umap = new UMAP();
await umap.fit(vectors);
console.log(umap.activeBackend); // 'gpu' | 'cpu': what actually ran
```

## Browser support

| Feature             | Supported in                       |
| ------------------- | ---------------------------------- |
| WebGPU k-NN and SGD | Chrome 113+, Edge 113+, Safari 18+ |
| CPU fallback        | Any modern browser / Node.js / Bun |

## Development

```bash
npm test        # Vitest unit tests
npm run build   # TypeScript → dist/
npm run dev     # real-time demo (examples/realtime/)
npm run demo:build  # demo as a static site (docs/.vitepress/dist/demo/)
```

## License

MIT — see [LICENSE](LICENSE).
