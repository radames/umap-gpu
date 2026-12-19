# Configuration

All options are passed through the `UMAPOptions` interface, shared by both the `fit` function and the `UMAP` class constructor.

```ts
interface UMAPOptions {
  nComponents?: number;
  nNeighbors?: number;
  nEpochs?: number;
  minDist?: number;
  spread?: number;
  learningRate?: number;
  repulsionStrength?: number;
  negativeSampleRate?: number;
  localConnectivity?: number;
  setOpMixRatio?: number;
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

Seeds the random number generator for reproducible results.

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

## Example: Full Configuration

```ts
import { UMAP } from 'umap-gpu';

const umap = new UMAP({
  nComponents:  2,     // 2D output
  nNeighbors:   20,    // wider neighborhood
  nEpochs:      300,   // custom epoch count
  minDist:      0.05,  // tighter clusters
  spread:       1.0,
  hnsw: {
    M:              16,
    efConstruction: 200,
    efSearch:       50,
  },
});

// Functional API accepts the same options:
import { fit } from 'umap-gpu';
const embedding = await fit(vectors, { nNeighbors: 20, minDist: 0.05 });
```
