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
    details: The optimization runs in compute shaders. In Chrome on an Apple-silicon Mac, 500 epochs over 2,000 points take about a second.
  - title: Exact nearest neighbors
    details: An exact k-NN search on the GPU, with no index and no WebAssembly, under Euclidean, cosine, correlation or Manhattan distance. In Chrome on an Apple M1 Pro, 10,000 points in 32 dimensions take about 0.1 s.
  - title: Follows umap-learn
    details: Graph construction, initialization and the optimization schedule match umap-learn 0.6.1 and are tested against its output.
  - title: Real-time API
    details: Run a few epochs per frame, change parameters mid-run, or cancel. Only the stages a change affects are recomputed.
  - title: CPU fallback
    details: Without WebGPU, or for small datasets, the same pipeline runs on the CPU, including an exact k-NN search for up to a few thousand points.
---
