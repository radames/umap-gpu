// Exact k-nearest neighbors of a training set with few dimensions. Returns the
// lists of knn.wgsl, distances and ties included, without computing every
// distance.
//
// The rows are sorted into blocks of nearby points (src/gpu/knn-blocks.ts),
// each with its bounding box. One invocation per point scans its own block,
// then the others outwards from it in sorted order, and skips every block whose
// box is farther than the worst distance it keeps.

override MANHATTAN: bool = false;
// vec4s per row, 1 to 4.
override WIDTH: u32 = 1u;

// As in knn.wgsl: far above the rounding error of adding 16 floats, so that a
// different order of the additions never skips a point that belongs in a list.
const MARGIN = 0.99999;

struct Params {
  n: u32,
  k: u32,
  block: u32,   // rows per block
  blocks: u32,
  offset: u32,  // first sorted row of this dispatch
  one: u32,     // 1, see `distance`
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rows: array<vec4<f32>>;   // sorted
@group(0) @binding(2) var<storage, read> boxes: array<vec4<f32>>;  // low, then high corner
// The index of every sorted row, then the smallest index of every block.
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(4) var<storage, read_write> outIdx: array<u32>;
@group(0) @binding(5) var<storage, read_write> outDist: array<f32>;

fn term(r: vec4<f32>) -> vec4<f32> {
  if (MANHATTAN) { return abs(r); }
  return r * r;
}

fn total(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> f32 {
  let acc = (a + b) + (c + d);
  return (acc.x + acc.y) + (acc.z + acc.w);
}

fn load(at: u32) -> mat4x4<f32> {
  var x = mat4x4<f32>();
  x[0] = rows[at];
  if (WIDTH > 1u) { x[1] = rows[at + 1u]; }
  if (WIDTH > 2u) { x[2] = rows[at + 2u]; }
  if (WIDTH > 3u) { x[3] = rows[at + 3u]; }
  return x;
}

// The compiler may fuse a product with the addition that follows it, which
// changes the last bits. A loop whose length it cannot know, and the reversed
// lanes, make it round as in knn.wgsl.
fn distance(x: mat4x4<f32>, at: u32) -> f32 {
  var a = mat4x4<f32>();
  for (var c = 0u; c < P.one; c++) {
    let d = x - load(at + c);
    a += mat4x4<f32>(term(d[0].wzyx), term(d[1].wzyx), term(d[2].wzyx), term(d[3].wzyx));
  }
  return total(a[0], a[1], a[2], a[3]);
}

fn gap(x: vec4<f32>, at: u32) -> vec4<f32> {
  return max(max(boxes[at] - x, x - boxes[at + WIDTH]), vec4<f32>());
}

// Distance from `x` to the box of block `b`.
fn box_distance(x: mat4x4<f32>, b: u32) -> f32 {
  let at = 2u * WIDTH * b;
  var g = mat4x4<f32>();
  g[0] = term(gap(x[0], at));
  if (WIDTH > 1u) { g[1] = term(gap(x[1], at + 1u)); }
  if (WIDTH > 2u) { g[2] = term(gap(x[2], at + 2u)); }
  if (WIDTH > 3u) { g[3] = term(gap(x[3], at + 3u)); }
  return total(g[0], g[1], g[2], g[3]);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let s = gid.x + P.offset;
  if (s >= P.n) { return; }
  let q = order[s];
  outIdx[q * P.k] = q;
  outDist[q * P.k] = 0.0;
  let kk = P.k - 1u;
  if (kk == 0u) { return; }
  let base = q * P.k + 1u;
  let last = base + kk - 1u;
  let x = load(s * WIDTH);
  let own = s / P.block;

  var count = 0u;
  var worst = bitcast<f32>(0x7f7fffffu);
  // Copies of one point: see below.
  var copies = false;
  // Step 2i - 1 visits block own + i, step 2i block own - i.
  var step = 0u;
  var steps = 2u * max(own, P.blocks - 1u - own) + 1u;
  loop {
    // Find the next block to scan before scanning it, so that the invocations
    // of a SIMD group scan theirs together.
    var b = P.blocks;
    while (step < steps) {
      let away = (step + 1u) / 2u;
      var candidate = select(own - away, own + away, (step & 1u) == 1u);
      if (copies) { candidate = step; }
      step++;
      // Below zero wraps around.
      if (candidate >= P.blocks) { continue; }
      let bound = MARGIN * box_distance(x, candidate);
      if (bound > worst || (copies && bound > 0.0)) { continue; }
      // Among copies of one point only the lowest indices are kept.
      if (worst == 0.0 && order[P.n + candidate] > outIdx[last]) { continue; }
      b = candidate;
      break;
    }
    if (b == P.blocks) { break; }

    let end = min(P.n, (b + 1u) * P.block);
    for (var r = b * P.block; r < end; r++) {
      let dist = distance(x, r * WIDTH);
      if (dist > worst || r == s) { continue; }
      let index = order[r];
      if (count == kk && dist == worst && index > outIdx[last]) { continue; }
      count = min(count + 1u, kk);
      var p = base + count - 1u;
      while (p > base) {
        let d = outDist[p - 1u];
        if (d < dist || (d == dist && outIdx[p - 1u] < index)) { break; }
        outDist[p] = d;
        outIdx[p] = outIdx[p - 1u];
        p--;
      }
      outDist[p] = dist;
      outIdx[p] = index;
      if (count == kk) { worst = outDist[last]; }
    }
    if (worst == 0.0 && !copies) {
      // The list is full of copies of this point, and the ones with the lowest
      // indices belong in it. Start again with the blocks in ascending order,
      // in which copies are sorted: the first ones usually fill the list.
      copies = true;
      step = 0u;
      steps = P.blocks;
      count = 0u;
      worst = bitcast<f32>(0x7f7fffffu);
    }
  }
}
