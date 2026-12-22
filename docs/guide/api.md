# API Reference

## `fit(vectors, opts?, onProgress?)`

Fit UMAP to the given high-dimensional vectors and return a low-dimensional embedding.

**Signature**

```ts
function fit(
  vectors: UMAPInput,
  opts?: UMAPOptions,
  onProgress?: ProgressCallback | FitOptions
): Promise<Float32Array>;
```

**Parameters**

| Parameter    | Type                             | Description                                                                                                              |
| ------------ | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `vectors`    | `UMAPInput`                      | High-dimensional input points: `number[][]`, `Float32Array[]`, or a flat `{ data, dim }`. See [`UMAPInput`](#umapinput). |
| `opts`       | `UMAPOptions`                    | Optional configuration. See [Configuration](/guide/configuration).                                                       |
| `onProgress` | `ProgressCallback \| FitOptions` | Optional progress callback, or `{ onProgress, signal }`. See [Progress and cancellation](#progress-and-cancellation).    |

**Returns**

A `Float32Array` of length `n × nComponents`, where `n` is the number of input points. Point `i` occupies indices `[i*nComponents, (i+1)*nComponents)`.

Throws on invalid input or options; see [Validation](#validation).

**Example**

```ts
import { fit } from '@radames/umap-gpu';

const embedding = await fit(vectors, { nNeighbors: 15, minDist: 0.1 }, (epoch, total) => {
  console.log(`Epoch ${epoch}/${total}`);
});
// embedding[i*2]   → x of point i
// embedding[i*2+1] → y of point i
```

**Pipeline**

1. [Exact or approximate neighbor search](/guide/configuration#nearest-neighbors) on WebGPU or the CPU
2. Fuzzy simplicial set construction (graph weights)
3. Spectral initialization
4. SGD optimization (WebGPU-accelerated, with CPU fallback)

The model `fit()` creates internally is disposed when it returns. Use the
[`UMAP`](#class-umap) class to keep a model for `transform()` or for real-time
updates.

---

## `class UMAP`

Stateful UMAP model supporting separate `fit` / `transform` / `fit_transform`
calls, and a step API for animating the optimization and re-laying out the
data when a parameter changes. See [Real-time use](/guide/getting-started#real-time-use).

The model caches its three stages: the k-NN search, the fuzzy graph, and the
layout (initialisation + SGD). [`setParams()`](#setparams-opts) invalidates only
the stages that depend on what changed.

Calls that touch the model (`fit`, `fit_transform`, `transform`,
`initializeFit`, `step`, `getEmbedding`) run one at a time, in call order: starting one while another is
in progress queues it. Don't await one of them from inside a progress callback
of another, which would wait forever.

### Constructor

```ts
new UMAP(opts?: UMAPOptions)
```

Throws if an option is out of range; see [Validation](#validation).

### Properties

#### `embedding`

```ts
embedding: Float32Array | null;
```

The training embedding, row-major `[n × nComponents]`: the result of the last
completed `fit()` or layout run, or, while a run is in progress, the latest
positions read by `getEmbedding()` (or the initial positions after
`initializeFit()`). `null` before the first fit. The model never mutates an
array after exposing it here, so it is safe to keep a reference.

#### `epoch`, `totalEpochs`

```ts
readonly epoch: number
readonly totalEpochs: number
```

Epochs completed by the current layout run, and its total. Both are `0`
before any run.

#### `isFinished`

```ts
readonly isFinished: boolean
```

`true` when the current run has completed (or was stopped by a progress
callback) and no `setParams()` change is waiting to be applied, i.e. `step()`
has nothing left to do.

#### `activeBackend`

```ts
readonly activeBackend: 'gpu' | 'cpu' | null
```

The backend running the current layout (the SGD): what `backend: 'auto'`
resolved to, or `'cpu'` after a GPU failure under `'auto'`. `null` before any
run. The k-NN search resolves `'auto'` separately, by its own size threshold
(see [`backend`](/guide/configuration#backend)).

#### `activeKnnAlgorithm`

```ts
readonly activeKnnAlgorithm: 'exact' | 'nn-descent' | 'refined' | 'reused' | null
```

The search used for the cached training neighbors, or `'refined'` / `'reused'` when the last call started from the previous lists (see [`RefitOptions`](#refitoptions)). Returns `null` before fitting and after `dispose()`. The algorithm can be selected with [`knnAlgorithm`](/guide/configuration#knnalgorithm).

### Methods

#### `fit(vectors, onProgress?)`

Train UMAP on `vectors`. Stores the resulting embedding in `this.embedding` and keeps a float32 copy of the training data for subsequent `transform()` calls.

```ts
async fit(vectors: UMAPInput, onProgress?: ProgressCallback | FitOptions): Promise<this>
```

Returns `this` for chaining. Calling `fit()` again recomputes every stage from
the new data and replaces the model, unless [`RefitOptions`](#refitoptions) let
it start from the previous neighbors or embedding. If the fit fails or is aborted, the
previous model (embedding, training data, cached stages) stays as it was. See [Progress and cancellation](#progress-and-cancellation).

#### `transform(vectors, normalize?)`

Project new (unseen) `vectors` into the embedding space learned by `fit()`. The training embedding is kept fixed; only the new-point positions are optimised.

As in umap-learn, each new point starts at the weighted mean of its training neighbors' positions (or exactly on a training point it duplicates), then runs 100 epochs of SGD (30 above 10,000 new points, or `nEpochs / 3` when `nEpochs` is set) at a quarter of `learningRate`, always on the CPU. The neighbors come from an exact search among the training points, with the metric of the fit, on the GPU or the CPU as [`backend`](/guide/configuration#backend) decides for `m × n × dim` work (`m` new points, `n` training points).

The input is validated and copied when `transform()` is called. The call then waits for model calls made before it (a `transform()` started during a `fit()` answers from the new model, once the fit is done), and yields to the event loop between epochs. Under `backend: 'auto'` the GPU search is used only from 48 new points.

```ts
async transform(vectors: UMAPInput, normalize?: boolean): Promise<Float32Array>
```

Must be called after `fit()` (or `initializeFit()`). Uses the neighbor count
and layout options that `this.embedding` was laid out with. Throws if the
model has not been fitted, has been disposed, or if the points have a
different dimensionality than the training data.

**Parameters**

| Parameter   | Type        | Description                                                                                                                                           |
| ----------- | ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `vectors`   | `UMAPInput` | High-dimensional input points to project.                                                                                                             |
| `normalize` | `boolean`   | When `true`, min-max normalises each dimension of the returned embedding to [0, 1]. The stored training embedding is never mutated. Default: `false`. |

Returns a `Float32Array` of shape `[nNew × nComponents]`.

#### `fit_transform(vectors, onProgress?, normalize?)`

Convenience method equivalent to calling `fit(vectors)` and returning the training embedding. More efficient than calling `fit()` then `transform()` on the same data.

```ts
async fit_transform(
  vectors: UMAPInput,
  onProgress?: ProgressCallback | FitOptions,
  normalize?: boolean
): Promise<Float32Array>
```

**Parameters**

| Parameter    | Type                             | Description                                                                                                                                           |
| ------------ | -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `vectors`    | `UMAPInput`                      | High-dimensional input points.                                                                                                                        |
| `onProgress` | `ProgressCallback \| FitOptions` | Optional progress callback, or `{ onProgress, signal }`. See [Progress and cancellation](#progress-and-cancellation).                                 |
| `normalize`  | `boolean`                        | When `true`, min-max normalises each dimension of the returned embedding to [0, 1]. The stored training embedding is never mutated. Default: `false`. |

**Example**

```ts
import { UMAP } from '@radames/umap-gpu';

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

#### `setParams(opts)`

Change options on a fitted (or initialized) model. Nothing is recomputed
right away: the next `step()` or `initializeFit()` rebuilds
only the stages that depend on what changed.

```ts
setParams(opts: UMAPOptions): this
```

| Changed option                                                                                                              | Recomputed                                                       |
| --------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `minDist`, `spread`, `learningRate`, `repulsionStrength`, `negativeSampleRate`, `nEpochs`, `nComponents`, `backend`, `init` | layout only                                                      |
| `localConnectivity`, `setOpMixRatio`, `graphBackend`, `nNeighbors` up to the neighbor count already searched                | fuzzy graph + layout                                             |
| `nNeighbors` above the count already searched (see [`maxNeighbors`](/guide/configuration#maxneighbors))                     | k-NN + graph + layout                                            |
| `metric`, `knnAlgorithm`                                                                                                    | k-NN + graph + layout                                            |
| `seed`                                                                                                                      | restart RNG, rebuild approximate neighbors and downstream stages |
| `debug`                                                                                                                     | nothing                                                          |

The new layout run starts from the current embedding (a warm start), so
points move from where they are instead of jumping to a new initialisation.
Passing `init` makes the next run start from that initialisation instead
(after that, later changes warm-start again). A changed `nComponents` also
starts from `init`.

Options are merged into the current ones; passing a key with the value
`undefined` resets it to its default. Throws, changing nothing, if the merged
options are invalid (see [Validation](#validation)). Returns `this`.

```ts
umap.setParams({ minDist: 0.5 }); // layout only
umap.setParams({ nNeighbors: 8 }); // graph from the cached k-NN, then layout
umap.setParams({ init: 'spectral' }); // re-initialize on the next step()
```

#### `initializeFit(vectors?, options?)`

Prepare a layout run without running any epoch, for driving the optimization
with `step()`. Returns the run's total number of epochs.

```ts
async initializeFit(vectors?: UMAPInput, options?: RefitOptions): Promise<number>
```

- **With `vectors`**: computes the k-NN, the fuzzy graph and the initial
  embedding of the new data, like the first half of `fit()`. `this.embedding`
  becomes the initial positions. If it fails, the previous model stays usable.
  The [`options`](#refitoptions) let data that changed a little start from the
  previous neighbors and embedding.
- **Without arguments**: starts a new run on the data already loaded, reusing
  the k-NN and graph if they are still valid for the current options, and
  starting from the current embedding (unless `init` was passed to
  `setParams()`). `initializeFit(undefined, { init: 'previous' })` starts from
  it in every case; the neighbor options only apply to new data.

#### `step(nEpochs?)`

Advance the current layout run by up to `nEpochs` epochs (default `1`) and
return the number of epochs completed so far in that run.

```ts
async step(nEpochs?: number): Promise<number>
```

If `setParams()` changed something since the last call, `step()` first
rebuilds what it invalidated and starts a new run (`epoch` restarts at 0 and
`totalEpochs` refers to the new run). Once the run has finished, `step()` is
a no-op that returns `totalEpochs`.

On the GPU, `step()` submits its epochs and returns without waiting for the
GPU to finish them (it waits once every 50 submitted epochs, so the backlog
stays bounded) and does not read the positions back; call `getEmbedding()`
when you need them. A readback costs a round trip, which is a few
milliseconds in Chrome and Safari but about 100 ms in Firefox, so in an
animation loop read back every few frames when it is slow.
When the run completes, the final embedding is read back into
`this.embedding` and the run's GPU buffers are released. If an epoch fails,
the run's GPU buffers are released, `step()` rejects, and the next `step()`
starts a new run.

A seeded run produces exactly the same embedding whether it is driven by
`fit()` or by `step()` calls of any size.

#### `getEmbedding()`

The current training embedding, also stored in `this.embedding`.

```ts
async getEmbedding(): Promise<Float32Array>
```

While a GPU run is in progress this is a **GPU → CPU readback**: a buffer
copy plus `mapAsync`, which costs little GPU time but a full round trip of
latency (well under a millisecond in Node on Apple silicon; more in browsers
and on discrete GPUs). Call it once per frame you draw, not after every
epoch. On the CPU it is a copy of the positions. Once a run has finished it
returns the stored result without copying.

#### `dispose()`

Free the GPU buffers of a layout run in progress, and drop the training data
kept for `transform()` and the cached k-NN and graph, so the garbage
collector can reclaim them. `embedding` stays available; `transform()` and
`step()` throw until `fit()` or `initializeFit(vectors)` is called again. A
`fit()` or `initializeFit()` in progress when `dispose()` is called rejects,
and so does a `step()` that is starting a new run or waiting on the GPU.
Calling `dispose()` more than once is safe.

With [`graphBackend: 'gpu'`](/guide/configuration#graphbackend) the model also
keeps GPU buffers between calls. They are released once the calls made before
`dispose()` have settled.

```ts
dispose(): void
```

### Progress and cancellation

`fit()` and `fit_transform()` (and the functional `fit()`) take either a
progress callback or a `FitOptions` object:

```ts
interface FitOptions extends RefitOptions {
  onProgress?: ProgressCallback;
  signal?: AbortSignal;
}
```

- **Progress**: on the CPU the callback runs after every epoch; on the GPU
  after each batch of up to 10 epochs. `epoch` is the zero-based index of the last epoch processed on the CPU or submitted to the GPU.
- **Stopping early**: if the callback returns `false`, the optimization stops
  after that epoch and the fit **resolves** with the partial embedding, which
  becomes the model (`isFinished` is `true`; `epoch` tells how far it got).
- **Aborting**: when `signal` aborts, the fit **rejects** with
  `signal.reason` (an `AbortError` `DOMException` by default) at the next
  epoch (CPU) or 10-epoch chunk (GPU), releases its GPU buffers, and leaves
  the previous model exactly as it was. An already-aborted signal rejects
  before any work. The k-NN search checks the signal about every 50 ms on
  the CPU and at WebGPU queue waits and readbacks.

On the CPU, `fit()` yields to the event loop about every 16 ms during the
optimization and every 50 ms during the k-NN search, so a page stays
responsive and an abort from a button click is seen promptly.

```ts
const controller = new AbortController();
cancelButton.onclick = () => controller.abort();
try {
  await umap.fit(vectors, { signal: controller.signal, onProgress: (e, n) => (bar.value = e / n) });
} catch (err) {
  if ((err as Error).name !== 'AbortError') throw err;
  // umap still holds the previous model, if any.
}
```

### Validation

Invalid input fails fast with a descriptive `Error`:

- **Options** (checked by the constructor and by `setParams()`): `nComponents` must be a positive integer, `nNeighbors` an integer `>= 2`, `maxNeighbors` (if set) an integer `>= 2`, `metric` one of `'euclidean'`, `'cosine'`, `'correlation'`, `'manhattan'`, `nEpochs` a non-negative integer, `spread > 0`, `0 <= minDist <= spread`, `learningRate`, `repulsionStrength`, `negativeSampleRate` and `localConnectivity` finite and `>= 0`, `0 <= setOpMixRatio <= 1`, `backend` one of `'auto'`, `'gpu'`, `'cpu'`, `graphBackend` one of `'cpu'`, `'gpu'`, and `init` `'spectral'`, `'random'` or a `Float32Array` of finite values.
- **`init` shape**: an array `init` must hold `n × nComponents` values; this is checked when the layout starts (`fit()`, `initializeFit()`, `step()`), and by `setParams()` when the model already has data.
- **Input** (checked by `fit()` and `transform()`): empty input, rows of different lengths, zero-length rows, `NaN` / `±Infinity` values, and values beyond the float32 range (about `±3.4e38`; data is processed as float32) are rejected. For `{ data, dim }`, `dim` must be a positive integer that divides `data.length`.
- **Point count**: `fit()` needs at least 2 points. `nNeighbors` counts the point itself; when `n <= nNeighbors` it is clamped to `n - 1` (as in umap-learn) instead of failing, and `transform()` uses the same clamped count.
- **Dimensionality**: `transform()` rejects points whose dimensionality differs from the training data.

---

## `isWebGPUAvailable()`

Fast synchronous heuristic: returns `true` if `navigator.gpu` exists in the current runtime.

```ts
function isWebGPUAvailable(): boolean;
```

> **Note:** A `true` result does **not** guarantee a WebGPU adapter can be
> acquired — `requestAdapter()` may still return `null` (no compatible GPU,
> or the browser has disabled WebGPU for the page). Use
> `checkWebGPUAvailable()` for a reliable async check.

**Example**

```ts
import { isWebGPUAvailable } from '@radames/umap-gpu';

if (isWebGPUAvailable()) {
  // navigator.gpu exists — GPU path will be attempted
}
```

---

## `checkWebGPUAvailable()`

Reliably check whether WebGPU is usable by attempting to acquire an adapter.
The result is cached — repeated calls are free.

```ts
function checkWebGPUAvailable(): Promise<boolean>;
```

**Example**

```ts
import { checkWebGPUAvailable } from '@radames/umap-gpu';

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
type UMAPInput = number[][] | Float32Array[] | { data: Float32Array; dim: number };
```

Accepted by `fit()`, `transform()` and `fit_transform()`. The flat form holds
`data.length / dim` points in row-major order and is split into row views
without copying, which avoids allocating one array per point for large inputs.

```ts
// 3 points in 4 dimensions
const data = new Float32Array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]);
const embedding = await fit({ data, dim: 4 });
```

### `UMAPOptions`

```ts
interface UMAPOptions {
  /** Embedding dimensionality (default: 2) */
  nComponents?: number;
  /** Neighborhood size, counting the point itself (default: 15) */
  nNeighbors?: number;
  /** Neighbor count the k-NN search computes, so setParams() can change nNeighbors up to it (default: nNeighbors) */
  maxNeighbors?: number;
  /** Distance between input points: 'euclidean', 'cosine', 'correlation' or 'manhattan' (default: 'euclidean') */
  metric?: UMAPMetric;
  /** Training search algorithm (default auto) */
  knnAlgorithm?: 'auto' | 'exact' | 'nn-descent';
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
  /** Initial embedding: 'spectral', 'random' or n × nComponents positions (default: 'spectral') */
  init?: UMAPInit;
  /** Where the k-NN search and the SGD run: 'auto', 'gpu' or 'cpu' (default: 'auto') */
  backend?: UMAPBackend;
  /** Where the fuzzy graph is built when the SGD runs on the GPU: 'cpu' or 'gpu' (default: 'cpu') */
  graphBackend?: 'cpu' | 'gpu';
  /** Random seed for reproducible results (default: none → Math.random) */
  seed?: number;
  /** Enable timing instrumentation via console.time/timeEnd (default: false) */
  debug?: boolean;
}
```

### `UMAPInit`

```ts
type UMAPInit = 'spectral' | 'random' | Float32Array;
```

See [`init`](/guide/configuration#init).

### `UMAPMetric`

```ts
type UMAPMetric = 'euclidean' | 'cosine' | 'correlation' | 'manhattan';
```

See [`metric`](/guide/configuration#metric).

### `UMAPBackend`

```ts
type UMAPBackend = 'auto' | 'gpu' | 'cpu';
```

See [`backend`](/guide/configuration#backend).

### `RefitOptions`

Options of `initializeFit(vectors, options)`, `fit()` and `fit_transform()`
for new data that is close to the data the model holds: the same items in the
same order, with features that changed a little. See
[Re-fitting data that changes](/guide/configuration#re-fitting-data-that-changes).

```ts
interface RefitOptions {
  neighbors?: 'search' | 'refine' | 'reuse'; // default 'search'
  refineRounds?: number; // default 1, for 'refine'
  init?: 'previous';
}
```

Options that do not fit what the model holds have no effect. The function
`fit()` always creates a new model, so they do nothing there.

### `FitOptions`

```ts
interface FitOptions extends RefitOptions {
  onProgress?: ProgressCallback;
  signal?: AbortSignal;
}
```

See [Progress and cancellation](#progress-and-cancellation).

### `ProgressCallback`

```ts
type ProgressCallback = (epoch: number, nEpochs: number) => void | boolean;
```

A function called during optimisation: after every epoch on the CPU, every 10
epochs on the GPU. `epoch` is the zero-based index of the last completed
epoch; `nEpochs` is the total number of epochs. Use these to compute a
fraction: `(epoch + 1) / nEpochs`. Return `false` to stop early and keep the
partial embedding.

```ts
const onProgress: ProgressCallback = (epoch, nEpochs) => {
  setProgress(epoch / nEpochs); // value in [0, 1)
};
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
