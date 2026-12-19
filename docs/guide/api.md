# API Reference

## `fit(vectors, opts?, onProgress?)`

Fit UMAP to the given high-dimensional vectors and return a low-dimensional embedding.

**Signature**

```ts
function fit(
  vectors: UMAPInput,
  opts?: UMAPOptions,
  onProgress?: ProgressCallback
): Promise<Float32Array>
```

**Parameters**

| Parameter | Type | Description |
|-----------|------|-------------|
| `vectors` | `UMAPInput` | High-dimensional input points: `number[][]`, `Float32Array[]`, or a flat `{ data, dim }`. See [`UMAPInput`](#umapinput). |
| `opts` | `UMAPOptions` | Optional configuration. See [Configuration](/guide/configuration). |
| `onProgress` | `ProgressCallback` | Optional callback invoked after each optimisation epoch. Receives `(epoch, nEpochs)`. |

**Returns**

A `Float32Array` of length `n × nComponents`, where `n` is the number of input points. Point `i` occupies indices `[i*nComponents, (i+1)*nComponents)`.

Throws on invalid input or options; see [Validation](#validation).

**Example**

```ts
import { fit } from 'umap-gpu';

const embedding = await fit(vectors, { nNeighbors: 15, minDist: 0.1 }, (epoch, total) => {
  console.log(`Epoch ${epoch}/${total}`);
});
// embedding[i*2]   → x of point i
// embedding[i*2+1] → y of point i
```

**Pipeline**

1. HNSW k-nearest neighbor search (`O(n log n)` via hnswlib-wasm)
2. Fuzzy simplicial set construction (graph weights)
3. SGD optimization (WebGPU-accelerated, with CPU fallback)

---

## `class UMAP`

Stateful UMAP model supporting separate `fit` / `transform` / `fit_transform` calls.

### Constructor

```ts
new UMAP(opts?: UMAPOptions)
```

Throws if an option is out of range; see [Validation](#validation).

### Properties

#### `embedding`

```ts
embedding: Float32Array | null
```

The low-dimensional embedding produced by the last `fit()` call. `null` before `fit()` is called.

### Methods

#### `fit(vectors, onProgress?)`

Train UMAP on `vectors`. Stores the resulting embedding in `this.embedding` and retains the HNSW index for subsequent `transform()` calls.

```ts
async fit(vectors: UMAPInput, onProgress?: ProgressCallback): Promise<this>
```

Returns `this` for chaining. Calling `fit()` again replaces the model and frees the previous HNSW index.

#### `transform(vectors, normalize?)`

Project new (unseen) `vectors` into the embedding space learned by `fit()`. The training embedding is kept fixed; only the new-point positions are optimised.

As in umap-learn, each new point starts at the weighted mean of its training neighbors' positions (or exactly on a training point it duplicates), then runs 100 epochs of SGD (30 above 10,000 new points, or `nEpochs / 3` when `nEpochs` is set) at a quarter of `learningRate`, always on the CPU.

```ts
async transform(vectors: UMAPInput, normalize?: boolean): Promise<Float32Array>
```

Must be called after `fit()`. Throws if the model has not been fitted, has been disposed, or if the points have a different dimensionality than the training data.

**Parameters**

| Parameter | Type | Description |
|-----------|------|-------------|
| `vectors` | `UMAPInput` | High-dimensional input points to project. |
| `normalize` | `boolean` | When `true`, min-max normalises each dimension of the returned embedding to [0, 1]. The stored training embedding is never mutated. Default: `false`. |

Returns a `Float32Array` of shape `[nNew × nComponents]`.

#### `fit_transform(vectors, onProgress?, normalize?)`

Convenience method equivalent to calling `fit(vectors)` and returning the training embedding. More efficient than calling `fit()` then `transform()` on the same data.

```ts
async fit_transform(
  vectors: UMAPInput,
  onProgress?: ProgressCallback,
  normalize?: boolean
): Promise<Float32Array>
```

**Parameters**

| Parameter | Type | Description |
|-----------|------|-------------|
| `vectors` | `UMAPInput` | High-dimensional input points. |
| `onProgress` | `ProgressCallback` | Optional callback invoked after each optimisation epoch. Receives `(epoch, nEpochs)`. |
| `normalize` | `boolean` | When `true`, min-max normalises each dimension of the returned embedding to [0, 1]. The stored training embedding is never mutated. Default: `false`. |

**Example**

```ts
import { UMAP } from 'umap-gpu';

const umap = new UMAP({ nNeighbors: 15, nComponents: 2 });

// Train with progress reporting
await umap.fit(trainVectors, (epoch, total) => {
  console.log(`${epoch}/${total}`);
});
console.log(umap.embedding); // Float32Array [nTrain × 2]

// Project new points
const newEmbedding = await umap.transform(testVectors);

// Or do both in one call:
const embedding = await umap.fit_transform(allVectors);
```

#### `dispose()`

Free the HNSW index kept for `transform()`. The index lives in WebAssembly
memory, which the garbage collector does not reclaim, so call this when you
are done with a model. `embedding` stays available; `transform()` throws until
`fit()` is called again. Calling `dispose()` more than once is safe.

```ts
dispose(): void
```

### Validation

Invalid input fails fast with a descriptive `Error`:

- **Options** (checked by the constructor and by `fit()`): `nComponents` must be a positive integer, `nNeighbors` an integer `>= 2`, `nEpochs` a non-negative integer, `spread > 0`, `0 <= minDist <= spread`, `learningRate`, `repulsionStrength`, `negativeSampleRate` and `localConnectivity` finite and `>= 0`, and `0 <= setOpMixRatio <= 1`.
- **Input** (checked by `fit()` and `transform()`): empty input, rows of different lengths, zero-length rows, and `NaN` / `±Infinity` values are rejected. For `{ data, dim }`, `dim` must be a positive integer that divides `data.length`.
- **Point count**: `fit()` needs at least 2 points. `nNeighbors` counts the point itself; when `n <= nNeighbors` it is clamped to `n - 1` (as in umap-learn) instead of failing, and `transform()` uses the same clamped count.
- **Dimensionality**: `transform()` rejects points whose dimensionality differs from the training data.

---

## `isWebGPUAvailable()`

Fast synchronous heuristic: returns `true` if `navigator.gpu` exists in the current runtime.

```ts
function isWebGPUAvailable(): boolean
```

> **Note:** A `true` result does **not** guarantee a WebGPU adapter can be
> acquired — `requestAdapter()` may still return `null` (no compatible GPU,
> or the browser has disabled WebGPU for the page).  Use
> `checkWebGPUAvailable()` for a reliable async check.

**Example**

```ts
import { isWebGPUAvailable } from 'umap-gpu';

if (isWebGPUAvailable()) {
  // navigator.gpu exists — GPU path will be attempted
}
```

---

## `checkWebGPUAvailable()`

Reliably check whether WebGPU is usable by attempting to acquire an adapter.
The result is cached — repeated calls are free.

```ts
function checkWebGPUAvailable(): Promise<boolean>
```

**Example**

```ts
import { checkWebGPUAvailable } from 'umap-gpu';

if (await checkWebGPUAvailable()) {
  console.log('WebGPU confirmed — GPU path active');
} else {
  console.log('Falling back to CPU path');
}
```

---

## Types

### `UMAPInput`

```ts
type UMAPInput =
  | number[][]
  | Float32Array[]
  | { data: Float32Array; dim: number };
```

Accepted by `fit()`, `transform()` and `fit_transform()`. The flat form holds
`data.length / dim` points in row-major order and is split into row views
without copying, which avoids allocating one array per point for large inputs.

```ts
// 3 points in 4 dimensions
const data = new Float32Array([
  0.1, 0.2, 0.3, 0.4,
  0.5, 0.6, 0.7, 0.8,
  0.9, 1.0, 1.1, 1.2,
]);
const embedding = await fit({ data, dim: 4 });
```

### `UMAPOptions`

```ts
interface UMAPOptions {
  /** Embedding dimensionality (default: 2) */
  nComponents?: number;
  /** Neighborhood size, counting the point itself (default: 15) */
  nNeighbors?: number;
  /** Number of optimization epochs (default: auto — 500 for <= 10k points, 200 otherwise) */
  nEpochs?: number;
  /** Minimum distance in the embedding (default: 0.1) */
  minDist?: number;
  /** Spread of the embedding (default: 1.0) */
  spread?: number;
  /** Initial SGD learning rate, decayed linearly to 0 (default: 1.0) */
  learningRate?: number;
  /** Weight of the repulsive (negative-sample) steps (default: 1.0) */
  repulsionStrength?: number;
  /** Negative samples per positive edge sample (default: 5) */
  negativeSampleRate?: number;
  /** Nearest neighbors assumed fully connected (default: 1.0) */
  localConnectivity?: number;
  /** 1 = fuzzy union, 0 = fuzzy intersection of the neighbor graphs (default: 1.0) */
  setOpMixRatio?: number;
  /** Random seed for reproducible results (default: none → Math.random) */
  seed?: number;
  /** Enable timing instrumentation via console.time/timeEnd (default: false) */
  debug?: boolean;
  /** HNSW index parameters */
  hnsw?: {
    M?: number;
    efConstruction?: number;
    efSearch?: number;
  };
}
```

### `ProgressCallback`

```ts
type ProgressCallback = (epoch: number, nEpochs: number) => void;
```

A function called after each optimisation epoch. `epoch` is the zero-based
index of the epoch that just completed; `nEpochs` is the total number of
epochs. Use these to compute a fraction: `epoch / nEpochs`.

```ts
const onProgress: ProgressCallback = (epoch, nEpochs) => {
  setProgress(epoch / nEpochs); // value in [0, 1)
};
```

### `KNNResult`

```ts
interface KNNResult {
  indices: number[][];
  distances: number[][];
}
```

### `FuzzyGraph`

```ts
interface FuzzyGraph {
  rows: Uint32Array;
  cols: Uint32Array;
  vals: Float32Array;
  nVertices: number;
}
```
