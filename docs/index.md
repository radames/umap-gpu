---
layout: home

hero:
  name: 'umap-gpu'
  text: 'GPU-accelerated UMAP'
  tagline: UMAP in the browser. The nearest-neighbor search and the layout run on WebGPU, and you can step the layout frame by frame.
  actions:
    - theme: brand
      text: Get Started
      link: /guide/getting-started
    - theme: alt
      text: API Reference
      link: /guide/api
    - theme: alt
      text: Live Demo
      link: /demo/
      target: _self

features:
  - title: WebGPU layout
    details: Compute shaders process graph edges in parallel and batch multiple epochs per submission.
  - title: Nearest neighbors
    details: Choose exact or approximate search under Euclidean, cosine, correlation or Manhattan distance. Automatic selection uses NN-descent for large training sets.
  - title: Follows umap-learn
    details: Graph construction, initialization and the optimization schedule match umap-learn 0.6.1 and are tested against its output.
  - title: Real-time API
    details: Run a few epochs per frame, change parameters mid-run, or cancel. Only the stages a change affects are recomputed.
  - title: CPU fallback
    details: Without WebGPU, or for small datasets, the same pipeline runs on the CPU, including both nearest-neighbor algorithms.
---
