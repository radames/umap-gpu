// Exact k-nearest neighbors: squared Euclidean distance, or Manhattan distance
// when the pipeline sets MANHATTAN (cosine and correlation are searched as
// squared Euclidean on unit rows, see src/metric.ts).
//
// One invocation per query row. It scans the training rows
// [trainStart, trainEnd) and keeps its best `k` in its own slice of the output
// buffers, a list sorted by distance with insertion from the back, so the
// n x n distance matrix is never stored. The lists persist across dispatches:
// the caller dispatches one tile of training rows after another, in ascending
// order, so that a tile stays in the GPU's caches while every query scans it.
//
// Ties: training rows are visited in ascending index order and an entry only
// moves in front of strictly larger distances, so equal distances stay in
// ascending index order and the lower index wins the last slot. The result is
// the first k of the rows sorted by (distance, index).
//
// Load each block of 16 query floats once for two consecutive candidates.
// mat4x4 packs the four independent vec4 accumulators. The addition order
// stays the same for both candidates, including an odd-sized final tile.
//
// Early exit: the terms are never negative, so the partial sums only grow, and
// a pair stops once both of them have reached the worst kept distance. A
// candidate that enters a list always ran the full loop, so its distance does
// not depend on when the others stopped.

// Sum |differences| instead of squared differences. A pipeline constant, so
// each pipeline compiles one loop and both share the list code below.
override MANHATTAN: bool = false;

// mat4x4s (16 dimensions each) between two early-exit checks. Rows of at most
// one block are never checked.
const CHECK_EVERY = 2u;

// Compilers may add the partial and the final sums in different orders (Metal
// does reorder them). This margin is far above the rounding error of adding 16
// floats, so a candidate that belongs in the list is never dropped.
const MARGIN = 0.99999;

struct Params {
  nQueries: u32,
  stride: u32,     // mat4x4s per padded row
  k: u32,          // entries per output row
  rowOffset: u32,  // first query row of this dispatch
  selfFirst: u32,  // 1: the queries are the training rows; row q gets itself at column 0
  trainStart: u32,
  trainEnd: u32,
  trainOffset: u32, // global index of row zero in the current training buffer
  queryOffset: u32, // likewise for the queries
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> train: array<mat4x4<f32>>;
@group(0) @binding(2) var<storage, read> queries: array<mat4x4<f32>>;
@group(0) @binding(3) var<storage, read_write> outIdx: array<u32>;
@group(0) @binding(4) var<storage, read_write> outDist: array<f32>;

// Metal adds the lanes in storage order when the loop below can exit early, and
// in reverse order when it cannot. Reversing them here keeps the distances the
// same in both cases; elsewhere it changes nothing (x + y = y + x).
fn terms(d: mat4x4<f32>) -> mat4x4<f32> {
  let r = mat4x4<f32>(d[0].wzyx, d[1].wzyx, d[2].wzyx, d[3].wzyx);
  if (MANHATTAN) {
    return mat4x4<f32>(abs(r[0]), abs(r[1]), abs(r[2]), abs(r[3]));
  }
  return mat4x4<f32>(r[0] * r[0], r[1] * r[1], r[2] * r[2], r[3] * r[3]);
}

fn sum(a: mat4x4<f32>) -> f32 {
  let acc = (a[0] + a[1]) + (a[2] + a[3]);
  return (acc.x + acc.y) + (acc.z + acc.w);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = gid.x + P.rowOffset;
  if (q >= P.nQueries) {
    return;
  }
  let stride = P.stride;
  let queryIndex = q + P.queryOffset;
  var base = q * P.k;
  var kk = P.k;
  if (P.selfFirst == 1u) {
    outIdx[base] = queryIndex;
    outDist[base] = 0.0;
    base += 1u;
    kk -= 1u;
  }
  if (kk == 0u) {
    return;
  }
  let qBase = q * stride;
  // The first tile starts with an empty list. Later tiles continue from the
  // number of candidates already visited (excluding self). No CPU-side
  // sentinel buffer or shifting of empty slots in the first k insertions.
  let start = P.trainOffset + P.trainStart;
  let skipped = P.selfFirst == 1u && queryIndex < start;
  var count = min(kk, start - select(0u, 1u, skipped));
  var worst = bitcast<f32>(0x7f7fffffu);
  if (count == kk) {
    worst = outDist[base + kk - 1u];
  }
  for (var first = P.trainStart; first < P.trainEnd; first += 2u) {
    let tBase0 = first * stride;
    let tBase1 = min(first + 1u, P.trainEnd - 1u) * stride;
    var a = mat4x4<f32>();
    var b = mat4x4<f32>();
    var c = 0u;
    loop {
      let blockEnd = min(c + CHECK_EVERY, stride);
      for (; c < blockEnd; c++) {
        let x = queries[qBase + c];
        a += terms(x - train[tBase0 + c]);
        b += terms(x - train[tBase1 + c]);
      }
      if (c == stride || MARGIN * min(sum(a), sum(b)) >= worst) { break; }
    }
    let ds = vec2<f32>(sum(a), sum(b));
    if (all(ds >= vec2<f32>(worst))) { continue; }
    for (var j = first; j < min(first + 2u, P.trainEnd); j++) {
      let index = P.trainOffset + j;
      if (P.selfFirst == 1u && index == queryIndex) { continue; }
      let dist = ds[j - first];
      if (dist < worst) {
        count = min(count + 1u, kk);
        var p = count - 1u;
        while (p > 0u && outDist[base + p - 1u] > dist) {
          outDist[base + p] = outDist[base + p - 1u];
          outIdx[base + p] = outIdx[base + p - 1u];
          p -= 1u;
        }
        outDist[base + p] = dist;
        outIdx[base + p] = index;
        if (count == kk) {
          worst = outDist[base + kk - 1u];
        }
      }
    }
  }
}
