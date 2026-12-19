import { loadHnswlib } from 'hnswlib-wasm';
import type { VectorRows } from './input.js';

export interface KNNResult {
  indices: number[][];
  distances: number[][];
}

export interface HNSWOptions {
  M?: number;
  efConstruction?: number;
  efSearch?: number;
}

/**
 * A built HNSW index that can be queried to find nearest neighbors in the
 * training data for new (unseen) points — used by UMAP.transform().
 */
export interface HNSWSearchableIndex {
  searchKnn(queryVectors: VectorRows, nNeighbors: number): KNNResult;
  /**
   * Release the underlying WASM index. Safe to call more than once;
   * `searchKnn()` throws afterwards.
   */
  dispose(): void;
}

/**
 * Compute k-nearest neighbors using HNSW (Hierarchical Navigable Small World)
 * via hnswlib-wasm: an O(n log n) approximate nearest neighbor search.
 *
 * Follows umap-learn's convention: each row holds `nNeighbors` entries and
 * the point itself is one of them, at column 0 with distance 0. So
 * `nNeighbors = 15` gives each point 14 other neighbors.
 */
export async function computeKNN(
  vectors: VectorRows,
  nNeighbors: number,
  opts: HNSWOptions = {}
): Promise<KNNResult> {
  const { knn } = await computeKNNWithIndex(vectors, nNeighbors, opts);
  return knn;
}

/**
 * Like computeKNN, but also returns the built HNSW index so it can be reused
 * later to project new points (used by UMAP.transform()).
 */
export async function computeKNNWithIndex(
  vectors: VectorRows,
  nNeighbors: number,
  opts: HNSWOptions = {}
): Promise<{ knn: KNNResult; index: HNSWSearchableIndex }> {
  const { M = 16, efConstruction = 200, efSearch = 50 } = opts;

  const lib = await loadHnswlib();
  const dim = vectors[0].length;
  const n = vectors.length;

  const hnswIndex = new lib.HierarchicalNSW('l2', dim, '');
  hnswIndex.initIndex(n, M, efConstruction, 200);
  hnswIndex.setEfSearch(Math.max(efSearch, nNeighbors));
  hnswIndex.addItems(vectors, false);

  const knnIndices: number[][] = [];
  const knnDistances: number[][] = [];
  const nOthers = nNeighbors - 1;

  for (let i = 0; i < n; i++) {
    // The search normally returns the point itself; if it doesn't (the search
    // is approximate, or duplicates crowd it out), the extra result covers it.
    const result = hnswIndex.searchKnn(vectors[i], Math.min(nNeighbors, n), undefined);
    const others = result.neighbors
      .map((idx: number, j: number) => ({ idx, dist: result.distances[j] }))
      .filter(({ idx }: { idx: number }) => idx !== i)
      .sort((a: { dist: number }, b: { dist: number }) => a.dist - b.dist)
      .slice(0, nOthers);

    knnIndices.push([i, ...others.map(({ idx }: { idx: number }) => idx)]);
    // hnswlib's 'l2' space returns SQUARED Euclidean distances.
    knnDistances.push([0, ...others.map(({ dist }: { dist: number }) => Math.sqrt(dist))]);
  }

  let disposed = false;
  const searchableIndex: HNSWSearchableIndex = {
    searchKnn(queryVectors: VectorRows, k: number): KNNResult {
      if (disposed) throw new Error('HNSW index has been disposed');
      const indices: number[][] = [];
      const distances: number[][] = [];

      for (const vec of queryVectors) {
        const result = hnswIndex.searchKnn(vec, k, undefined);
        const sorted = result.neighbors
          .map((idx: number, j: number) => ({ idx, dist: result.distances[j] }))
          .sort((a: { dist: number }, b: { dist: number }) => a.dist - b.dist)
          .slice(0, k);

        indices.push(sorted.map(({ idx }: { idx: number }) => idx));
        // hnswlib's 'l2' space returns SQUARED Euclidean distances.
        distances.push(sorted.map(({ dist }: { dist: number }) => Math.sqrt(dist)));
      }

      return { indices, distances };
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      // Embind objects own WASM heap memory that the JS GC never reclaims.
      // Deleting twice throws in embind, hence the flag above.
      (hnswIndex as unknown as { delete?: () => void }).delete?.();
    },
  };

  return { knn: { indices: knnIndices, distances: knnDistances }, index: searchableIndex };
}
