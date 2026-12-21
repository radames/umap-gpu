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

// Sum |differences| instead of squared differences. A pipeline constant, so
// each pipeline compiles one loop and both share the list code below.
override MANHATTAN: bool = false;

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

fn terms(d: mat4x4<f32>) -> mat4x4<f32> {
  if (MANHATTAN) {
    return mat4x4<f32>(abs(d[0]), abs(d[1]), abs(d[2]), abs(d[3]));
  }
  return mat4x4<f32>(d[0] * d[0], d[1] * d[1], d[2] * d[2], d[3] * d[3]);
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
    for (var c = 0u; c < stride; c++) {
      let x = queries[qBase + c];
      a += terms(x - train[tBase0 + c]);
      b += terms(x - train[tBase1 + c]);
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
