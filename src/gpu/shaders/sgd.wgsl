// UMAP SGD compute shader — processes one graph edge per GPU thread.
//
// Follows umap-learn's default ("compatibility") epoch: an edge fires when
// epoch_of_next_sample <= epoch; it then gets one attractive step on both
// endpoints and int((epoch - epoch_of_next_negative_sample) /
// epochs_per_negative_sample) repulsive steps on its head. Instead of
// updating the embedding in place (sequential, as in umap-learn), every step
// is computed from the positions at the start of the epoch and accumulated
// atomically into a forces buffer; the apply-forces pass then adds
// alpha * force to the embedding. This avoids write-write races between
// threads.

@group(0) @binding(0) var<storage, read>       epochs_per_sample : array<f32>;
@group(0) @binding(1) var<storage, read>       head              : array<u32>;  // edge source
@group(0) @binding(2) var<storage, read>       tail              : array<u32>;  // edge target
@group(0) @binding(3) var<storage, read>       embedding         : array<f32>;  // [n * nComponents], read-only
@group(0) @binding(4) var<storage, read_write> epoch_of_next_sample : array<f32>;
@group(0) @binding(5) var<uniform>             params            : Params;
@group(0) @binding(6) var<storage, read>       rng_seeds         : array<u32>;  // per-edge seed
@group(0) @binding(7) var<storage, read_write> forces            : array<atomic<i32>>;  // [n * nComponents]
@group(0) @binding(8) var<storage, read_write> epoch_of_next_negative_sample : array<f32>;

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
  a              : f32,
  b              : f32,
  gamma          : f32,   // repulsion strength
  negative_sample_rate : f32,
  alpha          : f32,
}

fn clip(v: f32) -> f32 {
  return max(-4.0, min(4.0, v));
}

// Simple xorshift RNG per thread
fn xorshift(seed: u32) -> u32 {
  var s = seed;
  s ^= s << 13u;
  s ^= s >> 17u;
  s ^= s << 5u;
  return s;
}

fn attraction(dist_sq: f32) -> f32 {
  if (dist_sq <= 0.0) { return 0.0; }
  return -2.0 * params.a * params.b * pow(dist_sq, params.b - 1.0)
         / (params.a * pow(dist_sq, params.b) + 1.0);
}

fn repulsion(dist_sq: f32) -> f32 {
  // Zero distance (including k == i): no update, as in umap-learn.
  if (dist_sq <= 0.0) { return 0.0; }
  return 2.0 * params.gamma * params.b
         / ((0.001 + dist_sq) * (params.a * pow(dist_sq, params.b) + 1.0));
}

fn position2(i: u32) -> vec2f {
  return vec2f(embedding[i * 2u], embedding[i * 2u + 1u]);
}

fn quantize2(gradient: vec2f) -> vec2i {
  return vec2i(clamp(gradient, vec2f(-4.0), vec2f(4.0)) * FORCE_SCALE);
}

// In 2D the head's position and force fit in registers. Quantize each
// sample before summing, so we preserve the generic path's integer sum
// while paying just four atomic adds per edge regardless of sample count.
fn update2(i: u32, j: u32, n_neg: u32, seed: u32) {
  let pos = position2(i);
  let delta = pos - position2(j);
  var force = quantize2(attraction(dot(delta, delta)) * delta);
  atomicAdd(&forces[j * 2u], -force.x);
  atomicAdd(&forces[j * 2u + 1u], -force.y);
  var rng = seed;
  for (var s = 0u; s < n_neg; s++) {
    rng = xorshift(rng);
    let diff = pos - position2(rng % params.n_vertices);
    force += quantize2(repulsion(dot(diff, diff)) * diff);
  }
  atomicAdd(&forces[i * 2u], force.x);
  atomicAdd(&forces[i * 2u + 1u], force.y);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
  let edge_idx = gid.x + gid.y * grid.x * 256u;
  if (edge_idx >= params.n_edges) { return; }

  let epoch = f32(params.current_epoch);
  // Edges without weight (eps <= 0) never fire.
  if (epoch_of_next_sample[edge_idx] > epoch) { return; }
  let eps = epochs_per_sample[edge_idx];
  if (eps <= 0.0) { return; }

  let i = head[edge_idx];
  let j = tail[edge_idx];
  let nc = params.n_components;

  epoch_of_next_sample[edge_idx] += eps;

  var n_neg = 0u;
  if (params.negative_sample_rate > 0.0 && params.gamma > 0.0) {
    let eps_neg = eps / params.negative_sample_rate;
    let next_neg = epoch_of_next_negative_sample[edge_idx];
    let n_neg_f = max(0.0, trunc((epoch - next_neg) / eps_neg));
    n_neg = u32(n_neg_f);
    epoch_of_next_negative_sample[edge_idx] = next_neg + n_neg_f * eps_neg;
  }

  // 2654435761u is the 32-bit golden-ratio hash constant (0x9E3779B1).
  var rng = xorshift(rng_seeds[edge_idx] + params.current_epoch * 2654435761u);
  if (nc == 2u) {
    update2(i, j, n_neg, rng);
    return;
  }

  // --- Attraction (both endpoints: umap-learn's move_other=True) ---
  var dist_sq : f32 = 0.0;
  for (var d = 0u; d < nc; d++) {
    let diff = embedding[i * nc + d] - embedding[j * nc + d];
    dist_sq += diff * diff;
  }

  let grad_coeff_attr = attraction(dist_sq);
  for (var d = 0u; d < nc; d++) {
    let diff = embedding[i * nc + d] - embedding[j * nc + d];
    let grad = clip(grad_coeff_attr * diff);
    atomicAdd(&forces[i * nc + d],  i32(grad * FORCE_SCALE));
    atomicAdd(&forces[j * nc + d], -i32(grad * FORCE_SCALE));
  }

  // --- Repulsion (negative samples) ---
  for (var s = 0u; s < n_neg; s++) {
    rng = xorshift(rng);
    let k = rng % params.n_vertices;

    var neg_dist_sq : f32 = 0.0;
    for (var d = 0u; d < nc; d++) {
      let diff = embedding[i * nc + d] - embedding[k * nc + d];
      neg_dist_sq += diff * diff;
    }
    let grad_coeff_rep = repulsion(neg_dist_sq);
    if (grad_coeff_rep <= 0.0) { continue; }

    for (var d = 0u; d < nc; d++) {
      let diff = embedding[i * nc + d] - embedding[k * nc + d];
      let grad = clip(grad_coeff_rep * diff);
      atomicAdd(&forces[i * nc + d], i32(grad * FORCE_SCALE));
    }
  }
}
