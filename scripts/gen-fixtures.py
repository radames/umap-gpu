#!/usr/bin/env python3
"""Generate umap-learn parity fixtures for the TypeScript tests.

Dev-only. Not needed to build, test or use the library: the output JSON is
committed at src/__tests__/fixtures/umap-learn-parity.json.

Usage (in a throwaway virtualenv, never the system Python):

    python -m venv .venv && .venv/bin/pip install umap-learn==0.6.1
    .venv/bin/python scripts/gen-fixtures.py

The script runs umap-learn's own functions on a small fixed dataset using
exact k-nearest neighbors (self at column 0, as umap-learn computes them for
small data), and records:

  * the exact k-NN (indices, float32 distances) the TS tests feed in,
  * sigmas / rhos from smooth_knn_dist,
  * directed membership strengths from compute_membership_strengths,
  * the symmetrized fuzzy graph from fuzzy_simplicial_set for a few
    set_op_mix_ratio / local_connectivity values,
  * the pruned graph and make_epochs_per_sample output used by the optimizer,
  * find_ab_params for several (min_dist, spread) pairs,
  * spectral_layout output (before noise and rescaling) for the pruned graph,
    which has two connected components, and for a larger connected graph,
  * trustworthiness / k-NN preservation of full umap-learn embeddings
    (several seeds), as the quality baseline. Embedding coordinates are not
    stored: different RNGs make them incomparable,
  * for the cosine, correlation and manhattan metrics, on the same dataset:
    the exact k-NN umap-learn's small-data path computes (its own distance
    functions, then fuzzy_simplicial_set on the distance matrix), sigmas /
    rhos and the symmetrized graph, checked against UMAP(metric=...).fit,
  * umap-learn's distances between rows with zero norm (and constant rows
    under correlation) and other rows,
  * component_layout (the meta-layout of a graph with more than 2 * dim
    components) under each metric.
"""

import json
import sys

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import umap
import umap.distances as dist
from sklearn.manifold import trustworthiness
from umap.spectral import component_layout, spectral_layout
from umap.umap_ import (
    compute_membership_strengths,
    find_ab_params,
    fuzzy_simplicial_set,
    make_epochs_per_sample,
    smooth_knn_dist,
)

OUT = "src/__tests__/fixtures/umap-learn-parity.json"
N_NEIGHBORS = 10  # deterministic stages (keeps the JSON small)
QUALITY_N_NEIGHBORS = 15  # umap-learn default, for the quality baseline
N_EPOCHS = 200
SEEDS = [0, 1, 2, 3, 4]


def make_dataset():
    """Three Gaussian blobs in 8-D; two of them overlap, so the pruned k=10
    graph has two connected components."""
    rs = np.random.RandomState(42)
    centers = rs.normal(scale=2.0, size=(3, 8))
    X = np.concatenate([c + rs.normal(size=(50, 8)) for c in centers])
    labels = np.repeat(np.arange(3), 50)
    # Round so the JSON round-trip is exact in both languages.
    return np.round(X, 6).astype(np.float64), labels


def exact_knn(X, k):
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    # Make sure self is at column 0 even with duplicate points.
    for i in range(len(X)):
        if idx[i, 0] != i:
            row = [i] + [j for j in idx[i] if j != i][: k - 1]
            idx[i] = row
    dist = np.take_along_axis(d, idx, axis=1)
    return idx.astype(np.int32), dist.astype(np.float32)


def f32(values):
    """float32 values as the shortest decimals that round-trip in float32
    (JS: Math.fround(x) recovers the exact value)."""
    return [float(str(v)) for v in np.asarray(values, dtype=np.float32)]


def coo_sorted(graph):
    g = scipy.sparse.coo_matrix(graph)
    g.sum_duplicates()
    order = np.lexsort((g.col, g.row))
    return {
        "rows": g.row[order].tolist(),
        "cols": g.col[order].tolist(),
        "vals": f32(g.data[order]),
    }


def knn_preservation(X, emb, k):
    def knn(Z):
        d = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d, np.inf)
        return np.argsort(d, axis=1, kind="stable")[:, :k]

    a, b = knn(X), knn(emb)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(X))]))


METRICS = ["cosine", "correlation", "manhattan"]


def metric_graph(X, metric):
    """umap-learn's small-data path (UMAP.fit below 4,096 points) for
    `metric`: the full distance matrix from its own distance function, then
    fuzzy_simplicial_set on it as a precomputed metric."""
    X32 = X.astype(np.float32)
    dmat = dist.numba_aware_pairwise_distances(X32, metric=dist.named_distances[metric])
    # No neighbor at the disconnection distance (2 for cosine and correlation),
    # which umap-learn would drop from the graph: the TS port keeps them.
    assert not np.any(dmat >= umap.umap_.DISCONNECTION_DISTANCES.get(metric, np.inf))
    assert np.all(np.diag(dmat) == 0)
    # Neighbors as fuzzy_simplicial_set selects them (stable sort: self first).
    knn_idx = np.stack([np.argsort(r, kind="mergesort")[:N_NEIGHBORS] for r in dmat])
    knn_dist = np.take_along_axis(dmat, knn_idx, axis=1)
    assert np.all(knn_idx[:, 0] == np.arange(len(X)))
    # No near-ties among the first N_NEIGHBORS + 1: the float32 search must
    # find the same lists.
    srt = np.sort(dmat, axis=1)[:, : N_NEIGHBORS + 1]
    assert np.min(np.diff(srt[:, 1:], axis=1) / srt[:, 2:]) > 1e-5
    g, sigmas, rhos = fuzzy_simplicial_set(
        dmat, N_NEIGHBORS, np.random.RandomState(0), "precomputed"
    )
    # The same graph as the estimator builds.
    ref = umap.UMAP(
        n_neighbors=N_NEIGHBORS, metric=metric, random_state=0, n_epochs=1,
        compatibility_layout=True,
    ).fit(X)
    assert abs(ref.graph_ - g).max() == 0
    return {
        "knnIndices": knn_idx.astype(np.int32).tolist(),
        "knnDistances": [f32(r) for r in knn_dist],
        "sigmas": f32(sigmas),
        "rhos": f32(rhos),
        "graph": coo_sorted(g),
    }


def degenerate_distances():
    """umap-learn's distances among rows with zero norm, constant rows,
    parallel and opposite rows."""
    D = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 2, 3, 4, 5],
            [2, 4, 6, 8, 10],
            [3, 3, 3, 3, 3],
            [-1, -2, -3, -4, -5],
            [0.5, -1, 2, 0, 1.5],
            [7, 7, 7, 7, 7],
            [5, 4, 3, 2, 1],
        ],
        dtype=np.float32,
    )
    out = {"data": D.astype(np.float64).tolist()}
    for metric in METRICS:
        dmat = dist.numba_aware_pairwise_distances(D, metric=dist.named_distances[metric])
        out[metric] = [[float(v) for v in r] for r in dmat]
    return out


def component_layouts():
    """component_layout for 6 components (more than 2 * dim, so umap-learn
    lays out the centroids spectrally), with the metric UMAP.fit passes (its
    numba distance function). The spread of the centres is chosen per metric
    so that the affinities exp(-d^2) are neither all ~0 nor all ~1."""
    labels = np.repeat(np.arange(6), 15)
    out = {"labels": labels.tolist(), "cases": {}}
    spread = {"euclidean": 0.3, "manhattan": 0.12, "cosine": 1.0, "correlation": 1.0}
    for metric in ["euclidean"] + METRICS:
        rs = np.random.RandomState(3)
        centers = rs.normal(scale=spread[metric], size=(6, 8))
        X = np.round(
            np.concatenate([c + 0.1 * spread[metric] * rs.normal(size=(15, 8)) for c in centers]),
            6,
        )
        meta = component_layout(
            X.astype(np.float32), 6, labels, 2, np.random.RandomState(0),
            metric=dist.named_distances[metric],
        )
        out["cases"][metric] = {
            "data": X.tolist(),
            "layout": [[float(v) for v in r] for r in meta],
        }
    return out


def main():
    X, labels = make_dataset()
    n = X.shape[0]
    knn_idx, knn_dist = exact_knn(X, N_NEIGHBORS)

    sigmas, rhos = smooth_knn_dist(knn_dist, float(N_NEIGHBORS), local_connectivity=1.0)
    m_rows, m_cols, m_vals, _ = compute_membership_strengths(
        knn_idx, knn_dist, sigmas, rhos
    )
    assert np.array_equal(m_rows, np.repeat(np.arange(n), N_NEIGHBORS))
    assert np.array_equal(m_cols, knn_idx.ravel())
    sigmas_lc2, rhos_lc2 = smooth_knn_dist(
        knn_dist, float(N_NEIGHBORS), local_connectivity=2.5
    )

    graphs = {}
    for mix, lc in [(1.0, 1.0), (0.0, 1.0), (0.5, 1.0), (1.0, 2.5)]:
        g, _, _ = fuzzy_simplicial_set(
            X,
            N_NEIGHBORS,
            np.random.RandomState(0),
            "euclidean",
            knn_indices=knn_idx,
            knn_dists=knn_dist,
            set_op_mix_ratio=mix,
            local_connectivity=lc,
        )
        graphs[f"mix{mix}_lc{lc}"] = coo_sorted(g)
    # Store each sparsity pattern once: graphs with the same pattern as the
    # union graph keep only their values.
    base = graphs["mix1.0_lc1.0"]
    for key, gr in graphs.items():
        if key != "mix1.0_lc1.0" and gr["rows"] == base["rows"] and gr["cols"] == base["cols"]:
            del gr["rows"], gr["cols"]

    # Pruning + epochs_per_sample exactly as simplicial_set_embedding does.
    g, _, _ = fuzzy_simplicial_set(
        X, N_NEIGHBORS, np.random.RandomState(0), "euclidean",
        knn_indices=knn_idx, knn_dists=knn_dist,
    )
    g = g.tocoo()
    g.sum_duplicates()
    g.data[g.data < (g.data.max() / float(N_EPOCHS))] = 0.0
    g.eliminate_zeros()
    pruned = coo_sorted(g)
    g = scipy.sparse.coo_matrix(
        (pruned["vals"], (pruned["rows"], pruned["cols"])), shape=(n, n)
    )
    eps = make_epochs_per_sample(np.asarray(pruned["vals"], dtype=np.float32), N_EPOCHS)
    pruned_edges = len(pruned["vals"])

    # Two connected components: spectral_layout takes the multi_component_layout
    # path (± unit-vector meta-layout, each component laid out spectrally).
    n_graph_components = int(scipy.sparse.csgraph.connected_components(g)[0])
    assert n_graph_components == 2
    spectral = spectral_layout(X, g.tocsr(), 2, np.random.RandomState(0))

    # A larger graph (n > 200) exercises the iterative eigensolver path in TS.
    rs = np.random.RandomState(7)
    centers = rs.normal(scale=1.5, size=(4, 5))
    X_large = np.round(
        np.concatenate([c + rs.normal(size=(100, 5)) for c in centers]), 4
    )
    li, ld = exact_knn(X_large, N_NEIGHBORS)
    g_large, _, _ = fuzzy_simplicial_set(
        X_large, N_NEIGHBORS, np.random.RandomState(0), "euclidean",
        knn_indices=li, knn_dists=ld,
    )
    assert scipy.sparse.csgraph.connected_components(g_large)[0] == 1
    spectral_large = spectral_layout(X_large, g_large, 2, np.random.RandomState(0))

    ab = []
    for min_dist, spread in [(0.1, 1.0), (0.0, 1.0), (0.5, 1.0), (0.25, 2.0), (0.001, 1.0)]:
        a, b = find_ab_params(spread, min_dist)
        ab.append({"minDist": min_dist, "spread": spread, "a": float(a), "b": float(b)})

    quality = []
    for seed in SEEDS:
        emb = umap.UMAP(
            n_neighbors=QUALITY_N_NEIGHBORS, random_state=seed, compatibility_layout=True
        ).fit_transform(X)
        quality.append(
            {
                "seed": seed,
                "trustworthiness": float(
                    trustworthiness(X, emb, n_neighbors=QUALITY_N_NEIGHBORS)
                ),
                "knnPreservation": knn_preservation(X, emb, QUALITY_N_NEIGHBORS),
            }
        )

    fixture = {
        "generator": "scripts/gen-fixtures.py",
        "umapLearnVersion": umap.__version__,
        "numpyVersion": np.__version__,
        "scipyVersion": scipy.__version__,
        "pythonVersion": sys.version.split()[0],
        "nNeighbors": N_NEIGHBORS,
        "qualityNNeighbors": QUALITY_N_NEIGHBORS,
        "nEpochs": N_EPOCHS,
        "data": X.tolist(),
        "labels": labels.tolist(),
        "knnIndices": knn_idx.tolist(),
        "knnDistances": [f32(r) for r in knn_dist],
        "sigmas": f32(sigmas),
        "rhos": f32(rhos),
        "sigmasLc2_5": f32(sigmas_lc2),
        "rhosLc2_5": f32(rhos_lc2),
        # In k-NN order: row i, column knnIndices[i][j] (rows/cols implied).
        "membershipVals": f32(m_vals),
        "graphs": graphs,
        # Pruned union graph (n_epochs=200): edge count and epochs_per_sample.
        "prunedEdges": pruned_edges,
        "epochsPerSample": [float(v) for v in eps],
        "graphComponents": n_graph_components,
        # sklearn's trustworthiness of that layout, to check the TS metric.
        "spectralLayoutTrustworthiness": float(
            trustworthiness(X, np.round(spectral.astype(np.float64), 8), n_neighbors=QUALITY_N_NEIGHBORS)
        ),
        "spectralLayout": [[round(float(v), 8) for v in r] for r in spectral],
        "spectralLarge": {
            "data": X_large.tolist(),
            "layout": [[round(float(v), 8) for v in r] for r in spectral_large],
        },
        "ab": ab,
        "quality": quality,
        # Same dataset, other metrics.
        "metrics": {m: metric_graph(X, m) for m in METRICS},
        "degenerate": degenerate_distances(),
        "componentLayout": component_layouts(),
    }
    with open(OUT, "w") as f:
        json.dump(fixture, f, separators=(",", ":"))
    print(f"wrote {OUT}")
    for q in quality:
        print(q)


if __name__ == "__main__":
    main()
