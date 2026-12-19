# Configuration

All options are passed through the `UMAPOptions` interface, shared by the `fit` function, the `UMAP` class constructor, and `UMAP.setParams()`.

```ts
interface UMAPOptions {
  nComponents?: number;
  nNeighbors?: number;
  maxNeighbors?: number;
  nEpochs?: number;
  minDist?: number;
  spread?: number;
  learningRate?: number;
  repulsionStrength?: number;
  negativeSampleRate?: number;
  localConnectivity?: number;
  setOpMixRatio?: number;
  init?: 'spectral' | 'random' | Float32Array;
  backend?: 'auto' | 'gpu' | 'cpu';
  seed?: number;
  debug?: boolean;
  hnsw?: {
    M?: number;
    efConstruction?: number;
    efSearch?: number;
  };
}
```

## Core Options

### `nComponents`

- **Type**: `number`
- **Default**: `2`

The number of dimensions in the output embedding. Use `2` for 2D scatter plots, `3` for 3D visualization. Must be a positive integer.

### `nNeighbors`

- **Type**: `number`
- **Default**: `15`

The size of the local neighborhood used when constructing the fuzzy topological representation. As in umap-learn, the count includes the point itself: `15` links each point to its 14 nearest other points. Higher values produce a more global view of the data structure; lower values focus on local structure.

Typical range: `5` – `50`. Must be an integer `>= 2`. When the dataset has `n <= nNeighbors` points, `n - 1` is used instead.

### `nEpochs`

- **Type**: `number`
- **Default**: `500` for ≤ 10 000 points, `200` otherwise

The number of SGD optimization iterations. More epochs generally give a higher-quality embedding at the cost of extra computation time. Must be a non-negative integer.

### `minDist`

- **Type**: `number`
- **Default**: `0.1`

The minimum distance between points in the 2D embedding. Smaller values allow points to cluster more tightly; larger values push clusters apart and spread the embedding out more uniformly.

Typical range: `0.0` – `0.99`. Must satisfy `0 <= minDist <= spread`.

### `spread`

- **Type**: `number`
- **Default**: `1.0`

The effective scale of the embedded points. Works in combination with `minDist` to control how tightly points are packed. Must be positive.

### `seed`

- **Type**: `number`
- **Default**: none (`Math.random`)

Seeds the random number generator for reproducible results. A seeded fit is
reproducible on each backend (CPU and GPU give different, but each
deterministic, results), and gives the same embedding whether it runs through
`fit()` or `step()`. Passing `seed` to `setParams()` restarts the random stream.

## Real-time Options

### `maxNeighbors`

- **Type**: `number`
- **Default**: `nNeighbors`

How many neighbors (counting the point itself) the k-NN search computes. Set
it above `nNeighbors` when you plan to change `nNeighbors` with `setParams()`,
for example from a slider: any `nNeighbors` up to `maxNeighbors` then builds
the graph from the first `nNeighbors` columns of the cached neighbor lists
instead of searching again. Raising `nNeighbors` above it triggers a new
search. Must be an integer `>= 2`; values below `nNeighbors` are ignored.

Each point's neighbor list is sorted by distance, so with an exact search the
first `k` columns of a wider search are exactly a `k`-neighbor search, and the
resulting graph and embedding are identical. With HNSW (approximate), a wider
search uses a larger candidate list (`ef = max(efSearch, k)`), so its first `k`
columns can only be as good or better than a direct `k` search: results can
differ slightly from a fit with `maxNeighbors` unset. The search costs more
for larger `maxNeighbors`.

### `init`

- **Type**: `'spectral' | 'random' | Float32Array`
- **Default**: `'spectral'`

How the embedding is initialised before SGD:

- `'spectral'`: umap-learn's spectral layout of the graph.
- `'random'`: uniform random positions (`uniform(-10, 10)`, as umap-learn).
- A `Float32Array` of `n × nComponents` finite values (row-major): your own
  starting positions, e.g. a previous embedding of the same points.

As in umap-learn, every initialisation is then rescaled per axis into
`[0, 10]`. Unlike umap-learn, an array `init` with duplicated rows does not
get a small jitter, so duplicated rows stay together. Non-finite values are
rejected by the constructor and `setParams()`; a wrong length is rejected
when the layout starts (or by `setParams()` on a model that has data).

After `setParams()`, the next layout run starts from the current embedding
(a warm start) and `init` is not used, unless `init` itself was passed to
`setParams()`.

### `backend`

- **Type**: `'auto' | 'gpu' | 'cpu'`
- **Default**: `'auto'`

Which SGD implementation optimizes the layout:

- `'auto'`: the GPU when WebGPU is available (`navigator.gpu` exists) and the
  dataset has at least **512 points**, otherwise the CPU. If the GPU fails
  (at start or mid-run), the run continues on the CPU with a console warning.
- `'gpu'`: always WebGPU; the fit rejects if WebGPU is unavailable or fails.
- `'cpu'`: never touches the GPU.

`UMAP.activeBackend` reports which one is running. `transform()` always runs
on the CPU.

The 512-point threshold is a heuristic, not a measured crossover for your
hardware. Measured with `npm run bench:realtime` (and the same code in
headless Chrome 159) on one Apple-silicon Mac, 16-dimensional clustered data,
`nNeighbors = 15`:

| Points | CPU, 5 epochs + readback | GPU, 5 epochs + readback | CPU, 500 epochs | GPU, 500 epochs |
| -----: | -----------------------: | -----------------------: | --------------: | --------------: |
|    100 |                   1.0 ms |                   1.0 ms |          107 ms |           57 ms |
|    250 |                   2.9 ms |                   0.9 ms |          283 ms |           57 ms |
|    500 |                   5.8 ms |                   0.9 ms |          604 ms |           60 ms |
|  1,000 |                  11.9 ms |                   1.0 ms |        1,179 ms |           64 ms |
|  2,000 |                  23.9 ms |                   1.2 ms |        2,394 ms |           81 ms |
|  4,000 |                  49.0 ms |                   1.6 ms |        5,004 ms |          122 ms |

(Chrome numbers; Node with the `webgpu` package was within about 10%.
Starting a GPU run with the pipelines already compiled took under 8 ms, and
the first device request plus shader compilation 5–7 ms.)

On that machine the GPU is level at 100 points and ahead from 250. The
threshold is set higher because GPUs with a slower readback (discrete cards,
other browsers and drivers) were not measured, and because below a few
hundred points the CPU costs only a few milliseconds per frame. Note that the
CPU optimizer runs on the main thread: at a few thousand points a CPU frame
no longer fits in a 60 fps budget. Set `backend` explicitly when you know your
target hardware.

## Advanced Options

These mirror the umap-learn parameters of the same name (`learning_rate`, `repulsion_strength`, `negative_sample_rate`, `local_connectivity`, `set_op_mix_ratio`), with the same defaults. Most users don't need to change them.

### `learningRate`

- **Type**: `number`
- **Default**: `1.0`

Initial SGD step size. It decays linearly to 0 over `nEpochs`. `transform()` uses a quarter of it. Must be `>= 0`.

### `repulsionStrength`

- **Type**: `number`
- **Default**: `1.0`

Weight of the repulsive steps taken for negative samples. Larger values push unrelated points further apart. Must be `>= 0`.

### `negativeSampleRate`

- **Type**: `number`
- **Default**: `5`

Number of negative (repulsive) samples drawn per positive edge sample. Higher values cost more time per epoch and give more repulsion. Must be `>= 0`; `0` disables repulsion.

### `localConnectivity`

- **Type**: `number`
- **Default**: `1.0`

How many nearest neighbors each point is assumed to be fully connected to (membership strength 1); may be fractional. Higher values make the graph more connected locally. Must be `>= 0`.

### `setOpMixRatio`

- **Type**: `number`
- **Default**: `1.0`

How the two directed neighbor graphs (i → j and j → i) are combined: `1` is a fuzzy union, `0` a fuzzy intersection, and values in between interpolate. Must be in `[0, 1]`.

## HNSW Options

Passed as a nested object under the `hnsw` key. These control the performance/accuracy trade-off of the k-NN graph construction stage.

### `hnsw.M`

- **Type**: `number`
- **Default**: `16`

The number of bidirectional links created for every new element in the HNSW graph. Higher values improve recall at the cost of memory and build time.

### `hnsw.efConstruction`

- **Type**: `number`
- **Default**: `200`

The size of the dynamic candidate list used during HNSW graph construction. Higher values build a more accurate index but take longer.

### `hnsw.efSearch`

- **Type**: `number`
- **Default**: `50`

The size of the dynamic candidate list used at query time. Increase this to improve recall at the cost of slower queries.

## Changing Options After a Fit

`UMAP.setParams()` takes the same options and recomputes only what depends
on them: layout options (`minDist`, `spread`, `learningRate`,
`repulsionStrength`, `negativeSampleRate`, `nEpochs`, `nComponents`,
`backend`, `init`) re-run the layout; `nNeighbors` (up to `maxNeighbors`),
`localConnectivity` and `setOpMixRatio` also rebuild the fuzzy graph from the
cached k-NN; a larger `nNeighbors` or new `hnsw` options search again. See
[`setParams()`](/guide/api#setparams-opts).

## Example: Full Configuration

```ts
import { UMAP } from '@radames/umap-gpu';

const umap = new UMAP({
  nComponents: 2, // 2D output
  nNeighbors: 20, // wider neighborhood
  nEpochs: 300, // custom epoch count
  minDist: 0.05, // tighter clusters
  spread: 1.0,
  hnsw: {
    M: 16,
    efConstruction: 200,
    efSearch: 50,
  },
});

// Functional API accepts the same options:
import { fit } from '@radames/umap-gpu';
const embedding = await fit(vectors, { nNeighbors: 20, minDist: 0.05 });
```
