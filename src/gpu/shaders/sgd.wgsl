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
//
// UMAP graphs are symmetric: (i, j) and (j, i) have the same weight, so they
// fire in the same epoch, and their attraction forces are exact opposites
// (float subtraction and the truncation in quantize are both sign-symmetric).
// With params.symmetric set, an edge therefore adds its head's force twice,
// once for the reverse edge, and skips the atomic adds on its tail. The sums
// are the same integers either way.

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
  symmetric      : u32,   // 1 if every edge has its reverse, with the same schedule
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

fn quantize(gradient: f32) -> i32 {
  return i32(clamp(gradient, -4.0, 4.0) * FORCE_SCALE);
}

// getSgdPipelines() prepends N_COMPONENTS as a constant, so the axis loops can
// be unrolled. Samples are quantized before summing, so the integer sum does
// not depend on how it is split into atomic adds. Axes past LOCAL_DIMS add to
// the forces buffer directly, because a larger local array spills.
const LOCAL_DIMS = min(N_COMPONENTS, 64u);

fn update(i: u32, j: u32, n_neg: u32, seed: u32) {
  let head_at = i * N_COMPONENTS;
  let tail_at = j * N_COMPONENTS;
  let symmetric = params.symmetric != 0u;
  var force : array<i32, LOCAL_DIMS>;

  // --- Attraction (both endpoints: umap-learn's move_other=True) ---
  var dist_sq = 0.0;
  for (var d = 0u; d < N_COMPONENTS; d++) {
    let diff = embedding[head_at + d] - embedding[tail_at + d];
    dist_sq += diff * diff;
  }
  var coeff = attraction(dist_sq);
  for (var d = 0u; d < N_COMPONENTS; d++) {
    var step = quantize(coeff * (embedding[head_at + d] - embedding[tail_at + d]));
    if (symmetric) {
      step *= 2;
    } else {
      atomicAdd(&forces[tail_at + d], -step);
    }
    if (d < LOCAL_DIMS) { force[d] = step; } else { atomicAdd(&forces[head_at + d], step); }
  }

  // --- Repulsion (negative samples) ---
  var rng = seed;
  for (var s = 0u; s < n_neg; s++) {
    rng = xorshift(rng);
    let sample_at = (rng % params.n_vertices) * N_COMPONENTS;
    dist_sq = 0.0;
    for (var d = 0u; d < N_COMPONENTS; d++) {
      let diff = embedding[head_at + d] - embedding[sample_at + d];
      dist_sq += diff * diff;
    }
    coeff = repulsion(dist_sq);
    for (var d = 0u; d < N_COMPONENTS; d++) {
      let step = quantize(coeff * (embedding[head_at + d] - embedding[sample_at + d]));
      if (d < LOCAL_DIMS) { force[d] += step; } else { atomicAdd(&forces[head_at + d], step); }
    }
  }

  for (var d = 0u; d < LOCAL_DIMS; d++) { atomicAdd(&forces[head_at + d], force[d]); }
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
  let rng = xorshift(rng_seeds[edge_idx] + params.current_epoch * 2654435761u);
  update(i, j, n_neg, rng);
}
