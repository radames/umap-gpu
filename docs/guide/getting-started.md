# Getting Started

## Installation

::: code-group

```bash [bun]
bun add umap-gpu
```

```bash [npm]
npm install umap-gpu
```

```bash [pnpm]
pnpm add umap-gpu
```

:::

## Quick Start

The simplest way to use umap-gpu is the `fit` functional API. Pass an array of high-dimensional vectors and get back a flat `Float32Array` containing the 2D coordinates.

```ts
import { fit } from 'umap-gpu';

const vectors = [
  [0.1, 0.4, 0.9, /* ... */],
  [0.2, 0.3, 0.8, /* ... */],
  // thousands more...
];

const embedding = await fit(vectors);
// embedding[i*2]   → x coordinate of point i
// embedding[i*2+1] → y coordinate of point i
```

The function automatically uses WebGPU acceleration when available and silently falls back to CPU otherwise. The algorithm follows [umap-learn](https://github.com/lmcinnes/umap) 0.6.1 with its default settings; options use the same defaults (`nNeighbors` counts the point itself, as there).

## Train Once, Project Many Times

Use the `UMAP` class when you need to embed a training set and later project new, unseen points into the same space — without retraining.

```ts
import { UMAP } from 'umap-gpu';

const umap = new UMAP({ nNeighbors: 15, minDist: 0.1 });

// Train on your dataset
await umap.fit(trainVectors);
console.log(umap.embedding); // Float32Array [nTrain × 2]

// Project new points (training embedding stays fixed)
const projected = await umap.transform(newVectors);
// Float32Array [nNew × 2]

// Free the WASM k-NN index when you no longer need transform()
umap.dispose();
```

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
import { isWebGPUAvailable } from 'umap-gpu';

if (isWebGPUAvailable()) {
  console.log('Running on GPU');
} else {
  console.log('Running on CPU fallback');
}
```
