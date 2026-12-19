# Browser Support

umap-gpu works in any modern JavaScript environment. The WebGPU acceleration layer is automatically enabled when available; otherwise the library falls back to a pure CPU implementation of the same algorithm.

## WebGPU Support

| Browser / Runtime | WebGPU k-NN and SGD | Notes                           |
| ----------------- | ------------------- | ------------------------------- |
| Chrome 113+       | ✅                  | Stable since May 2023           |
| Edge 113+         | ✅                  | Same Chromium base              |
| Safari 18+        | ✅                  | macOS Sequoia / iOS 18          |
| Firefox           | ⏳                  | Behind a flag, not yet stable   |
| Node.js           | ❌                  | No GPU path (CPU fallback used) |
| Bun               | ❌                  | No GPU path (CPU fallback used) |

## CPU Fallback

| Environment        | Supported |
| ------------------ | --------- |
| Any modern browser | ✅        |
| Node.js 18+        | ✅        |
| Bun 1.0+           | ✅        |
| Deno               | ✅        |

The CPU fallback is always available. Its k-NN search computes the same exact neighbors as the GPU (see [Nearest neighbors](/guide/configuration#nearest-neighbors) for how long it takes). Its SGD is a port of umap-learn's sequential SGD, where each edge update sees the positions left by the previous one. The GPU path computes all of an epoch's updates from the same positions and applies them together, so the two paths do not produce identical coordinates, even with the same `seed`. Both are tested against umap-learn for embedding quality (trustworthiness and k-NN preservation), and both are deterministic for a given `seed` on a given backend. `transform()` always optimizes on the CPU; its neighbor search follows `backend`.

There is no WebAssembly dependency.

## Checking at Runtime

```ts
import { isWebGPUAvailable } from '@radames/umap-gpu';

if (isWebGPUAvailable()) {
  console.log('WebGPU available — using GPU path');
} else {
  console.log('WebGPU not available — using CPU fallback');
}
```

The library calls this check internally; you only need it if you want to branch your own logic based on GPU availability.
