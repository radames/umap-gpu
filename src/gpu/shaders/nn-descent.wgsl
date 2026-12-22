// One invocation owns a row throughout a round. Neighbor indices (including
// the "new edge" flag) are double-buffered. Distances are only read by their
// owner, so they can be updated in place.
override SPLIT: bool = false;
override MANHATTAN: bool = false;
// For rows of many blocks: skip repeated candidates before computing their
// distance, and stop a distance once it exceeds the row's worst.
override WIDE: bool = false;

struct Params {
  n: u32,
  stride: u32,
  width: u32,
  leaf: u32,
  trees: u32,
  round: u32,
  offset: u32,
  rowsPerBuffer: u32,
  salt: u32,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> data0: array<mat4x4<f32>>;
@group(0) @binding(2) var<storage, read> data1: array<mat4x4<f32>>;
@group(0) @binding(3) var<storage, read> data2: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read> data3: array<mat4x4<f32>>;
// With no trees (a refinement), `forest` holds the starting lists: `width`
// distinct ids per row, the row itself first.
@group(0) @binding(5) var<storage, read> forest: array<u32>;
@group(0) @binding(6) var<storage, read> prev: array<u32>;
@group(0) @binding(7) var<storage, read_write> next: array<u32>;
@group(0) @binding(8) var<storage, read_write> dist: array<f32>;

fn block(row: u32, col: u32) -> mat4x4<f32> {
  if (!SPLIT) { return data0[row * P.stride + col]; }
  let idx = (row % P.rowsPerBuffer) * P.stride + col;
  switch row / P.rowsPerBuffer {
    case 0u: { return data0[idx]; }
    case 1u: { return data1[idx]; }
    case 2u: { return data2[idx]; }
    default: { return data3[idx]; }
  }
}

const INDEX = 0x7fffffffu;
const NEW = 0x80000000u;

// Direct-mapped set of the ids this row has seen, stored plus one. A collision
// evicts an entry, which only repeats a distance: `offer` rejects candidates
// that are already listed.
const SEEN = 1024u;
var<private> seen: array<u32, SEEN>;

fn unseen(id: u32) -> bool {
  let slot = id % SEEN;
  if (seen[slot] == id + 1u) { return false; }
  seen[slot] = id + 1u;
  return true;
}

// Random candidates per row and round of a refinement, which reach neighbors
// that no path of the starting lists leads to. As `escapeId` in nn-descent.ts.
const ESCAPES = 4u;

fn escape_id(q: u32, i: u32) -> u32 {
  var x = (q * 0x9e3779b1u) ^ (P.salt + (P.round*ESCAPES + i) * 0x85ebca6bu);
  x = (x ^ (x >> 15u)) * 0xc2b2ae35u;
  x = (x ^ (x >> 13u)) * 0x27d4eb2fu;
  return (x ^ (x >> 16u)) % P.n;
}

fn total(sum: mat4x4<f32>) -> f32 {
  let acc = (sum[0]+sum[1]) + (sum[2]+sum[3]);
  return (acc.x + acc.y) + (acc.z + acc.w);
}

fn offer(q: u32, j: u32, worst: f32) -> f32 {
  if (q == j) { return worst; }
  var sum = mat4x4<f32>();
  for (var i = 0u; i < P.stride; i++) {
    let d = block(q, i) - block(j, i);
    if (MANHATTAN) {
      sum += mat4x4<f32>(abs(d[0]), abs(d[1]), abs(d[2]), abs(d[3]));
    } else {
      sum += mat4x4<f32>(d[0]*d[0], d[1]*d[1], d[2]*d[2], d[3]*d[3]);
    }
    // Every term is non-negative, so a partial sum bounds the distance.
    if (WIDE && (i & 3u) == 3u && total(sum) > worst) { return worst; }
  }
  let d = total(sum);
  if (d > worst) { return worst; }

  // Candidates may arrive repeatedly, in arbitrary order. Locate an
  // existing entry before moving anything, including for zero-distance ties.
  let last = (q+1u)*P.width - 1u;
  if (d == worst && j >= (next[last] & INDEX)) { return worst; }
  var lo = q*P.width + 1u;
  var hi = last;
  while (lo < hi) {
    let mid = (lo+hi) / 2u;
    let id = next[mid] & INDEX;
    if (id == j) { return worst; }
    if (dist[mid] < d || (dist[mid] == d && id < j)) {
      lo = mid+1u;
    } else {
      hi = mid;
    }
  }
  if ((next[lo] & INDEX) == j) { return worst; }
  for (var i = last; i > lo; i--) {
    next[i] = next[i-1u];
    dist[i] = dist[i-1u];
  }
  next[lo] = j | NEW;
  dist[lo] = d;
  return dist[last];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = gid.x + P.offset;
  if (q >= P.n) { return; }
  let base = q*P.width;
  next[base] = q;
  dist[base] = 0.0;
  if (WIDE) { _ = unseen(q); }
  if (P.round == 0u) {
    var worst = 3.402823466e38;
    for (var i = 1u; i < P.width; i++) {
      next[base+i] = INDEX;
      dist[base+i] = worst;
    }
    if (P.trees == 0u) {
      for (var i = 1u; i < P.width; i++) {
        // Lists left on the GPU by an earlier search still have their flags.
        worst = offer(q, forest[base+i] & INDEX, worst);
      }
      return;
    }
    if (WIDE) {
      // As below: find an unseen candidate first, then compute its distance.
      let count = P.trees * P.leaf;
      var c = 0u;
      while (c < count) {
        var id = q;
        while (c < count) {
          let t = c / P.leaf;
          let candidate = forest[2u*t*P.n + forest[(2u*t+1u)*P.n + q] + c % P.leaf];
          c++;
          if (unseen(candidate)) { id = candidate; break; }
        }
        worst = offer(q, id, worst);
      }
      return;
    }
    for (var t = 0u; t < P.trees; t++) {
      let start = 2u*t*P.n + forest[(2u*t+1u)*P.n + q];
      for (var j = 0u; j < P.leaf; j++) {
        worst = offer(q, forest[start+j], worst);
      }
    }
  } else {
    for (var i = 1u; i < P.width; i++) {
      let id = prev[base+i] & INDEX;
      next[base+i] = id;
      if (WIDE) { _ = unseen(id); }
    }
    var worst = dist[base+P.width-1u];
    if (P.trees == 0u) {
      for (var i = 0u; i < ESCAPES; i++) {
        let id = escape_id(q, i);
        if (!WIDE || unseen(id)) { worst = offer(q, id, worst); }
      }
    }
    if (WIDE) {
      // Advance to the next unseen candidate before computing a distance, so
      // that the invocations of a SIMD group compute theirs together instead
      // of waiting for one another at every repeated candidate.
      var i = 1u;
      var j = 1u;
      while (i < P.width) {
        var id = q;
        while (i < P.width) {
          let hop = prev[base+i];
          let candidate = prev[(hop & INDEX)*P.width + j];
          j++;
          if (j == P.width) {
            j = 1u;
            i++;
          }
          if (((hop | candidate) & NEW) != 0u && unseen(candidate & INDEX)) {
            id = candidate & INDEX;
            break;
          }
        }
        worst = offer(q, id, worst);
      }
      return;
    }
    for (var i = 1u; i < P.width; i++) {
      let hop = prev[base+i];
      let row = (hop & INDEX)*P.width;
      for (var j = 1u; j < P.width; j++) {
        let candidate = prev[row+j];
        if (((hop | candidate) & NEW) != 0u) {
          worst = offer(q, candidate & INDEX, worst);
        }
      }
    }
  }
}
