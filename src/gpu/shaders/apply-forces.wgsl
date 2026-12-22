// Apply-forces shader — second pass of the two-pass GPU SGD.
//
// After the SGD pass has atomically accumulated all gradients into the forces
// buffer, this shader applies each element's accumulated force to the
// embedding and resets the accumulator to zero for the next epoch.

@group(0) @binding(0) var<storage, read_write> embedding : array<f32>;
@group(0) @binding(1) var<storage, read_write> forces    : array<i32>;
@group(0) @binding(2) var<uniform>             params    : Params;

// Shared uniform layout with sgd.wgsl.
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

// Must match FORCE_SCALE in sgd.wgsl
const FORCE_SCALE : f32 = 4096.0;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
  let idx = gid.x + gid.y * grid.x * 256u;
  if (idx >= params.n_vertices * params.n_components) { return; }

  // Each invocation owns one element, and accumulation finished in the
  // previous dispatch, so clearing the force needs no atomics.
  embedding[idx] += params.alpha * f32(forces[idx]) / FORCE_SCALE;
  forces[idx] = 0;
}
