# Getting Started

## Installation

::: code-group

```bash [bun]
bun add @radames/umap-gpu
```

```bash [npm]
npm install @radames/umap-gpu
```

```bash [pnpm]
pnpm add @radames/umap-gpu
```

:::

## Quick Start

The simplest way to use umap-gpu is the `fit` functional API. Pass an array of high-dimensional vectors and get back a flat `Float32Array` containing the 2D coordinates.

```ts
import { fit } from '@radames/umap-gpu';

const vectors = [
  [0.1, 0.4, 0.9 /* ... */],
  [0.2, 0.3, 0.8 /* ... */],
  // thousands more...
];

const embedding = await fit(vectors);
// embedding[i*2]   → x coordinate of point i
// embedding[i*2+1] → y coordinate of point i
```

The optimization runs on WebGPU when it is available and the dataset has at least 512 points, and on the CPU otherwise (including if the GPU fails). The algorithm follows [umap-learn](https://github.com/lmcinnes/umap) 0.6.1 with its default settings; options use the same defaults (`nNeighbors` counts the point itself, as there).

## Train Once, Project Many Times

Use the `UMAP` class when you need to embed a training set and later project new, unseen points into the same space — without retraining.

```ts
import { UMAP } from '@radames/umap-gpu';

const umap = new UMAP({ nNeighbors: 15, minDist: 0.1 });

// Train on your dataset
await umap.fit(trainVectors);
console.log(umap.embedding); // Float32Array [nTrain × 2]

// Project new points (training embedding stays fixed)
const projected = await umap.transform(newVectors);
// Float32Array [nNew × 2]

// Release the cached training data and graph when you no longer need transform()
umap.dispose();
```

## Real-time Use

For small datasets (hundreds to a few thousand points) you can animate the
optimization and re-lay out the data instantly when a parameter changes.
`initializeFit()` computes the training k-NN, graph and initial positions; `step()`
advances the layout a few epochs at a time; `getEmbedding()` reads the
current positions:

```ts
import { UMAP } from '@radames/umap-gpu';

const umap = new UMAP({ nNeighbors: 15, maxNeighbors: 50, seed: 42 });
await umap.initializeFit(vectors);

let busy = false;
async function frame() {
  if (!busy && !umap.isFinished) {
    busy = true;
    await umap.step(5); // 5 epochs per frame
    draw(await umap.getEmbedding()); // one GPU readback per frame
    busy = false;
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// A slider changes a parameter: the next step() re-lays out from the
// current positions, recomputing only what depends on the change.
minDistSlider.oninput = () => umap.setParams({ minDist: Number(minDistSlider.value) });
// nNeighbors up to maxNeighbors reuses the cached k-NN search.
neighborsSlider.oninput = () => umap.setParams({ nNeighbors: Number(neighborsSlider.value) });
```

`fit()` runs the same machinery to the end and accepts an `AbortSignal` to
cancel it; a progress callback returning `false` stops early. See
[Progress and cancellation](/guide/api#progress-and-cancellation).

The `backend` option (`'auto'`, `'gpu'`, `'cpu'`) chooses where the
optimization runs; `'auto'` uses the GPU from 512 points. See
[`backend`](/guide/configuration#backend).

### Demo

The [live demo](https://radames.github.io/umap-gpu/demo/) starts with 2,000
points in ten clusters. The point selector goes up to 1,000,000. Above 10,000
points the demo runs the model in a Web Worker. Switching point counts stops
the current worker. Large runs cache only the requested neighbors, so raising
the neighbor count can trigger a new search.

Use the search and initialization selectors to compare runs. In the demo,
automatic initialization uses spectral below 500,000 points and random from
500,000 onward. The library default remains spectral. For a local test, run
`npm run dev` and open `/?points=100000` on the development server.

## Typed-Array Input

Besides `number[][]`, every method accepts `Float32Array[]` or a single flat
row-major `Float32Array` with its dimensionality. The flat form avoids
allocating one array per point:

```ts
// n points × 128 dimensions, row-major
const data = new Float32Array(n * 128);
const embedding = await fit({ data, dim: 128 });
```

Inputs are validated up front: empty input, rows of different lengths and
`NaN` / `Infinity` values throw a descriptive error. See
[Validation](/guide/api#validation).

## Check GPU Availability

```ts
import { isWebGPUAvailable } from '@radames/umap-gpu';

if (isWebGPUAvailable()) {
  console.log('Running on GPU');
} else {
  console.log('Running on CPU fallback');
}
```
