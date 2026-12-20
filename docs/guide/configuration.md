# Configuration

All options are passed through the `UMAPOptions` interface, shared by the `fit` function, the `UMAP` class constructor, and `UMAP.setParams()`.

```ts
interface UMAPOptions {
  nComponents?: number;
  nNeighbors?: number;
  maxNeighbors?: number;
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
`1e-7`. umap-learn also drops neighbors at distance 2 (exactly opposite
vectors) under cosine and correlation; here they keep their weight.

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

The search is exact and each point's neighbor list is sorted by distance (ties
by index), so the first `k` columns of a wider search are exactly a
`k`-neighbor search: the graph and embedding are identical to a fit with
`maxNeighbors` unset. A larger `maxNeighbors` costs little extra search time
(the distances are computed either way) and `n × maxNeighbors` memory.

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

The SGD's 512-point threshold is a heuristic, not a measured crossover for your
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

## Nearest neighbors

The k-NN search is exact (brute force under [`metric`](#metric)): every pair
of points is compared, so there is no index to tune and no approximation. umap-learn is
exact below 4,096 points and uses approximate NN-descent above, so on larger
datasets this graph can differ slightly from (and is at least as accurate as)
umap-learn's. Data is processed as float32. The GPU accumulates squared
distances in float32 and the CPU in float64, so the two can order two
nearly equidistant neighbors differently.

The cost is `O(n² · dim)`. Time for the search alone, `nNeighbors = 50`,
clustered data, median of warm runs, on an Apple M1 Pro (16 GB, macOS) that
was also running other work (so treat these as rough). WebKit is Playwright's
build of Safari's engine; `—` was not measured.

| Points × dim | Chrome 159 GPU | Chrome CPU | Firefox 162 GPU | Firefox CPU | WebKit GPU | WebKit CPU |
| -----------: | -------------: | ---------: | --------------: | ----------: | ---------: | ---------: |
|     500 × 32 |           8 ms |      15 ms |          100 ms |       15 ms |       6 ms |       9 ms |
|   1,000 × 32 |          12 ms |      50 ms |          100 ms |       43 ms |       8 ms |      25 ms |
|   2,000 × 32 |          18 ms |     157 ms |          151 ms |      283 ms |      15 ms |      82 ms |
|   5,000 × 32 |          38 ms |      1.6 s |          107 ms |       1.5 s |      31 ms |     458 ms |
|  10,000 × 32 |         110 ms |      5.9 s |          108 ms |       5.2 s |      67 ms |      1.6 s |
|    500 × 384 |          55 ms |     124 ms |          100 ms |      113 ms |      11 ms |      30 ms |
|  2,000 × 384 |          55 ms |      2.2 s |          109 ms |       1.8 s |      35 ms |     486 ms |
|  5,000 × 384 |         172 ms |     13.4 s |          219 ms |      11.4 s |     112 ms |      3.0 s |
| 10,000 × 384 |         480 ms |     46.9 s |               — |           — |          — |          — |

Firefox pays about 100 ms per GPU readback, which sets its floor; the
`'auto'` threshold is near where that floor meets the CPU time. Below it,
Chrome and WebKit would save only tens of milliseconds on the GPU, less than
the first device request and shader compilation (up to about 140 ms on the
first call). Time `examples/realtime/knn-bench.html` (`npm run dev`) on your
own hardware.

The metric does not change these times. On the same machine, at 2,000 × 32
and 10,000 × 32, cosine, correlation and Manhattan searches were within 6% of
Euclidean on both backends in Chrome 159, Firefox 162 and WebKit (for example
Chrome GPU 17 / 74 ms, Chrome CPU 96–103 ms / 2.3–2.4 s for every metric).

The CPU search is practical up to a few thousand points at hundreds of
dimensions, or around ten thousand at tens of dimensions; it runs on the main
thread but yields every 50 ms. Beyond that, use WebGPU. The GPU search needs
the training data (`n × dim` float32, rounded up to a multiple of 16 values
per row; cosine and correlation add one column when a row has zero norm) and the neighbor lists (`n × maxNeighbors`, 8 bytes each) to fit
within the device's storage-buffer limit (often 128 MiB to 4 GiB); otherwise
`'auto'` falls back to the CPU and `'gpu'` rejects with the sizes involved.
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
cached k-NN; a larger `nNeighbors` or a different `metric` searches again. See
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
