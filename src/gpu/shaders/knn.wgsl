// Exact k-nearest neighbors: squared Euclidean distance, or Manhattan distance
// when the pipeline sets MANHATTAN (cosine and correlation are searched as
// squared Euclidean on unit rows, see src/metric.ts).
//
// One invocation per query row. It scans the training rows
// [trainStart, trainEnd) and keeps its best `k` in its own slice of the output
// buffers, a list sorted by distance with insertion from the back, so the
// n x n distance matrix is never stored. The lists persist across dispatches:
// the caller fills outDist with FLT_MAX once, then dispatches one tile of
// training rows after another, in ascending order, so that a tile stays in
// the GPU's caches while every query scans it.
//
// Ties: training rows are visited in ascending index order and an entry only
// moves in front of strictly larger distances, so equal distances stay in
// ascending index order and the lower index wins the last slot. The result is
// the first k of the rows sorted by (distance, index).
//
// Rows are zero-padded to a multiple of 16 floats and read as vec4s, four per
// iteration with independent accumulators.

// Sum |differences| instead of squared differences. A pipeline constant, so
// each pipeline compiles one loop and both share the list code below.
override MANHATTAN: bool = false;

struct Params {
  nQueries: u32,
  dim4: u32,       // vec4s per row, a multiple of 4
  k: u32,          // entries per output row
  rowOffset: u32,  // first query row of this dispatch
  selfFirst: u32,  // 1: the queries are the training rows; row q gets itself at column 0
  trainStart: u32,
  trainEnd: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> train: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outIdx: array<u32>;
@group(0) @binding(4) var<storage, read_write> outDist: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = gid.x + P.rowOffset;
  if (q >= P.nQueries) {
    return;
  }
  let dim4 = P.dim4;
  var base = q * P.k;
  var kk = P.k;
  if (P.selfFirst == 1u) {
    outIdx[base] = q;
    outDist[base] = 0.0;
    base += 1u;
    kk -= 1u;
  }
  if (kk == 0u) {
    return;
  }
  let qBase = q * dim4;

  var worst = outDist[base + kk - 1u];
  for (var j = P.trainStart; j < P.trainEnd; j++) {
    if (P.selfFirst == 1u && j == q) {
      continue;
    }
    let tBase = j * dim4;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var c = 0u; c < dim4; c += 4u) {
      let d0 = queries[qBase + c] - train[tBase + c];
      let d1 = queries[qBase + c + 1u] - train[tBase + c + 1u];
      let d2 = queries[qBase + c + 2u] - train[tBase + c + 2u];
      let d3 = queries[qBase + c + 3u] - train[tBase + c + 3u];
      if (MANHATTAN) {
        a0 += abs(d0);
        a1 += abs(d1);
        a2 += abs(d2);
        a3 += abs(d3);
      } else {
        a0 += d0 * d0;
        a1 += d1 * d1;
        a2 += d2 * d2;
        a3 += d3 * d3;
      }
    }
    let acc = (a0 + a1) + (a2 + a3);
    let dist = (acc.x + acc.y) + (acc.z + acc.w);
    if (dist < worst) {
      var p = kk - 1u;
      while (p > 0u && outDist[base + p - 1u] > dist) {
        outDist[base + p] = outDist[base + p - 1u];
        outIdx[base + p] = outIdx[base + p - 1u];
        p -= 1u;
      }
      outDist[base + p] = dist;
      outIdx[base + p] = j;
      worst = outDist[base + kk - 1u];
    }
  }
}
