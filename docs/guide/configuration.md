# Configuration

All options are passed through the `UMAPOptions` interface, shared by the `fit` function, the `UMAP` class constructor, and `UMAP.setParams()`.

```ts
interface UMAPOptions {
  nComponents?: number;
  nNeighbors?: number;
  maxNeighbors?: number;
  knnAlgorithm?: 'auto' | 'exact' | 'nn-descent';
  metric?: 'euclidean' | 'cosine' | 'correlation' | 'manhattan';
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

### `knnAlgorithm`

- **Type** `'auto' | 'exact' | 'nn-descent'`
- **Default** `'auto'`

Selects the neighbor search for training. With `k = max(nNeighbors, maxNeighbors)`, automatic selection uses NN-descent when `k <= 64`, `n >= 8 × k²`, and there are at least 65,536 points on WebGPU or 4,096 on the CPU. The search stays exact for wider neighborhoods because expanding all two-hop paths grows quadratically in `k`. The GPU threshold is higher because its tiled exact search remains competitive at tens of thousands of points. These thresholds are heuristics.

Use `'exact'` to compare all pairs, or `'nn-descent'` to use approximation earlier. A search for self alone or every row always uses the exact path. Read `model.activeKnnAlgorithm` after fitting to see the algorithm used. Changing `knnAlgorithm` invalidates the cached neighbors. `transform()` always uses exact search.

### `metric`

- **Type**: `'euclidean' | 'cosine' | 'correlation' | 'manhattan'`
- **Default**: `'euclidean'`

The distance between input points that the nearest-neighbor search uses, with
umap-learn's definitions. The embedding itself is always laid out with
Euclidean distances.

- `'euclidean'` — straight-line distance; the default for coordinates and
  features on comparable scales.
- `'cosine'` — `1 - cos θ`, in `[0, 2]`: use it when only a vector's
  direction matters, such as text or image embeddings.
- `'correlation'` — `1 - r`, the Pearson correlation of the two rows: cosine
  after subtracting each row's mean, for profiles where each row's offset and
  scale should not matter.
- `'manhattan'` — sum of absolute differences: use it for counts or features
  that add up independently, where one large difference should not dominate.

As in umap-learn, a zero vector (under correlation, a constant row) is at
distance 0 from another one and 1 from every other row. Cosine and
correlation are computed from float32 unit vectors, accurate to about
`1e-7`. As in umap-learn, the fuzzy graph excludes neighbors whose computed cosine or correlation distance reaches 2 (opposite vectors). Float32 rounding can affect this cutoff.

All four metrics run on the GPU and the CPU, for `fit()` and `transform()`;
`transform()` uses the metric the model was fitted with. Changing `metric`
with `setParams()` runs the search again.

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

With exact search, each point's neighbor list is sorted by distance (ties
by index), so the first `k` columns of a wider search are exactly a
`k`-neighbor search: the graph and embedding are identical to a fit with
`maxNeighbors` unset. A larger `maxNeighbors` costs little extra search time
(the distances are computed either way) and `n × maxNeighbors` memory. With NN-descent, a wider search can change the candidate pool, runtime and resulting graph.

### `init`

- **Type**: `'spectral' | 'random' | Float32Array`
- **Default**: `'spectral'`

How the embedding is initialised before SGD:

- `'spectral'` follows umap-learn's spectral layout. Above 1,024 connected components, component centers use a shuffled grid to avoid a dense matrix of pairwise affinities. Each component still uses its own layout.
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

Where the [nearest-neighbor search](#nearest-neighbors) and the SGD
optimization run:

- `'auto'`: the GPU when WebGPU is available (`navigator.gpu` exists) and the
  work is large enough, otherwise the CPU. The SGD uses the GPU from
  **512 points**; the k-NN search from **5 × 10⁷** distance terms
  (`n² · dim / 2`, about 1,800 points at 32 dimensions or 510 at 384; see
  [Nearest neighbors](#nearest-neighbors)). If the GPU fails (at start,
  mid-run, or for a dataset beyond the device's buffer limits), that stage
  continues on the CPU with a console warning.
- `'gpu'`: always WebGPU; the fit rejects if WebGPU is unavailable or fails.
- `'cpu'`: never touches the GPU.

`UMAP.activeBackend` reports where the SGD is running; with `debug: true`
the console also says where the k-NN ran. `transform()` searches its
neighbors with the same rule (`m × n × dim` terms for `m` new points) and
always optimizes on the CPU.

The 512-point threshold is a heuristic. GPU setup and readback costs vary by browser and device. Set `backend` explicitly to choose a backend for your hardware.

## Nearest neighbors

### Approximate training search

[umap-learn](https://github.com/lmcinnes/umap/blob/master/umap/umap_.py) uses approximate nearest neighbors from 4,096 points in its compatibility pipeline. The browser implementation uses a variant of NN-descent. Five randomized kd-trees seed each point's list. Each round checks new two-hop paths in the previous graph. CPU and WebGPU share the same partitions for a given seed. Both return actual distances to the selected neighbors, with self first. This differs from PyNNDescent's candidate generation and can miss true neighbors, especially in high dimensions.

For `w = max(36, k)` and fixed feature count, working memory grows linearly with the number of points. GPU search stores three arrays of `n × w` four-byte entries and 40 bytes of partition data per point, plus input and readback buffers. The padded matrix can span four storage buffers. Each candidate array still has to fit one binding. A large batch may also exhaust available memory before reaching a binding limit.

### Exact search

Every pair is compared. WebGPU accumulates distances in float32 and the CPU in float64, so nearly equidistant neighbors may swap order. The GPU streams the training data and neighbor lists in batches. Each input buffer normally holds at most 64 MiB and each output or readback buffer at most 16 MiB. A single wider row must fit the device's storage limit. These caps apply to individual GPU buffers and exclude host memory.

The cost is `O(n² · dim)`.

### Running large fits

Prefer a flat `Float32Array` and leave `maxNeighbors` unset unless you plan to reuse a wider search. The fitted model keeps a copy of the training data, neighbor lists and fuzzy graph for updates. Call `dispose()` to retain just the embedding. Graph construction and spectral initialization run synchronously on the host. Use a Web Worker for large interactive workloads. Random initialization avoids the eigensolver at the cost of different starting positions.

If allocation fails or a row exceeds device limits, `backend: 'auto'` falls back to CPU and `'gpu'` rejects.
Values whose squared (or, for `'manhattan'`, absolute) distances would
overflow float32 are handled the same way; cosine and correlation search unit
vectors, which cannot overflow.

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

## Changing Options After a Fit

`UMAP.setParams()` takes the same options and recomputes only what depends
on them: layout options (`minDist`, `spread`, `learningRate`,
`repulsionStrength`, `negativeSampleRate`, `nEpochs`, `nComponents`,
`backend`, `init`) re-run the layout; `nNeighbors` (up to `maxNeighbors`),
`localConnectivity` and `setOpMixRatio` also rebuild the fuzzy graph from the
cached k-NN; a larger `nNeighbors`, a different `metric` or a different `knnAlgorithm` searches again. Changing `seed` also invalidates approximate neighbors. See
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
  maxNeighbors: 50, // search once for up to 50 neighbors
  backend: 'auto', // k-NN and SGD on WebGPU when worthwhile
});

// Functional API accepts the same options:
import { fit } from '@radames/umap-gpu';
const embedding = await fit(vectors, { nNeighbors: 20, minDist: 0.05 });
```
