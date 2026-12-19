---
layout: home

hero:
  name: 'umap-gpu'
  text: 'GPU-accelerated UMAP'
  tagline: UMAP in the browser. The layout runs on WebGPU, and you can step it frame by frame.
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
  - title: Follows umap-learn
    details: Graph construction, initialization and the optimization schedule match umap-learn 0.6.1 and are tested against its output.
  - title: Real-time API
    details: Run a few epochs per frame, change parameters mid-run, or cancel. Only the stages a change affects are recomputed.
  - title: CPU fallback
    details: Without WebGPU, or below 512 points, the same pipeline runs on the CPU.
---
