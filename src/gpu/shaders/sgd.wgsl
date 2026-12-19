// UMAP SGD compute shader — processes one graph edge per GPU thread.
// Computes attraction and repulsion forces and accumulates them atomically
// into a forces buffer. A separate apply-forces pass then updates embeddings,
// eliminating write-write races on shared vertex positions.

@group(0) @binding(0) var<storage, read>       epochs_per_sample : array<f32>;
@group(0) @binding(1) var<storage, read>       head              : array<u32>;  // edge source
@group(0) @binding(2) var<storage, read>       tail              : array<u32>;  // edge target
@group(0) @binding(3) var<storage, read>       embedding         : array<f32>;  // [n * nComponents], read-only
@group(0) @binding(4) var<storage, read_write> epoch_of_next_sample : array<f32>;
@group(0) @binding(5) var<uniform>             params            : Params;
@group(0) @binding(6) var<storage, read>       rng_seeds         : array<u32>;  // per-edge seed
@group(0) @binding(7) var<storage, read_write> forces            : array<atomic<i32>>;  // [n * nComponents]

// Scale factor for quantizing f32 gradients into i32 for atomic accumulation.
// Gradients are clipped to [-4, 4], so one contribution is at most 16384 and a
// single coordinate can absorb ~131k contributions per epoch before the i32
// accumulator overflows (a hub vertex with very high in-degree is the risk).
// The quantization step is 1/4096 ≈ 2.4e-4.
const FORCE_SCALE : f32 = 4096.0;

struct Params {
  n_edges        : u32,
  n_vertices     : u32,
  n_components   : u32,
  current_epoch  : u32,
  n_epochs       : u32,
  alpha          : f32,   // learning rate (applied by apply-forces pass)
  a              : f32,
  b              : f32,
  gamma          : f32,   // repulsion strength
  negative_sample_rate : u32,
}

fn clip(v: f32, lo: f32, hi: f32) -> f32 {
  return max(lo, min(hi, v));
}

// Simple xorshift RNG per thread
fn xorshift(seed: u32) -> u32 {
  var s = seed;
  s ^= s << 13u;
  s ^= s >> 17u;
  s ^= s << 5u;
  return s;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let edge_idx = gid.x;
  if (edge_idx >= params.n_edges) { return; }

  // Only process this edge if its epoch has come
  if (epoch_of_next_sample[edge_idx] > f32(params.current_epoch)) { return; }

  let i = head[edge_idx];
  let j = tail[edge_idx];
  let nc = params.n_components;

  // --- Attraction ---
  var dist_sq : f32 = 0.0;
  for (var d = 0u; d < nc; d++) {
    let diff = embedding[i * nc + d] - embedding[j * nc + d];
    dist_sq += diff * diff;
  }
  dist_sq = max(dist_sq, 1e-6);  // floor distance, matching the reference

  let pow_b = pow(dist_sq, params.b);
  let grad_coeff_attr =
    -2.0 * params.a * params.b * (pow_b / dist_sq) / (params.a * pow_b + 1.0);

  for (var d = 0u; d < nc; d++) {
    let diff = embedding[i * nc + d] - embedding[j * nc + d];
    let grad = clip(grad_coeff_attr * diff, -4.0, 4.0);
    // Accumulate atomically to avoid write-write races across threads.
    atomicAdd(&forces[i * nc + d],  i32(grad * FORCE_SCALE));
    atomicAdd(&forces[j * nc + d], -i32(grad * FORCE_SCALE));
  }

  epoch_of_next_sample[edge_idx] += epochs_per_sample[edge_idx];

  // --- Repulsion (negative samples) ---
  // A fixed number of negative samples per active edge, matching the reference
  // (n_neg = negative_sample_rate for every edge processed this epoch).
  // 2654435761u is the 32-bit golden-ratio hash constant (0x9E3779B1).
  var rng = xorshift(rng_seeds[edge_idx] + params.current_epoch * 2654435761u);

  for (var s = 0u; s < params.negative_sample_rate; s++) {
    rng = xorshift(rng);
    let k = rng % params.n_vertices;

    var neg_dist_sq : f32 = 0.0;
    for (var d = 0u; d < nc; d++) {
      let diff = embedding[i * nc + d] - embedding[k * nc + d];
      neg_dist_sq += diff * diff;
    }
    neg_dist_sq = max(neg_dist_sq, 1e-6);

    let grad_coeff_rep = 2.0 * params.gamma * params.b
                         / ((0.001 + neg_dist_sq) * (params.a * pow(neg_dist_sq, params.b) + 1.0));

    for (var d = 0u; d < nc; d++) {
      let diff = embedding[i * nc + d] - embedding[k * nc + d];
      let grad = clip(grad_coeff_rep * diff, -4.0, 4.0);
      atomicAdd(&forces[i * nc + d], i32(grad * FORCE_SCALE));
    }
  }
}
