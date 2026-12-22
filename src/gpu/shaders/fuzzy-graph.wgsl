// The fuzzy graph of fuzzy-set.ts, built from neighbor lists on the GPU, and
// the SGD schedule of its edges. Three passes, one invocation per point:
//   strengths: bandwidth of each point, then the strength of its links;
//   combine:   both directions of every link, combined into graph edges;
//   schedule:  sampling periods and seeds of the edges, for one layout run.
//
// Every link (q, c) of the lists owns two edge slots: (q, c) and its reverse
// (c, q). When c lists q too, c's own link writes the reverse edge, so the
// second slot stays empty (weight 0). Empty and pruned slots get the period
// -1, with which sgd.wgsl skips them.
//
// The graph is symmetric to the bit, as the SGD's `symmetric` branch needs: a
// weight is computed from the two strengths in the order of the point ids,
// whichever row computes it, and the period from nothing but the weight.

struct Params {
  n             : u32,
  width         : u32,  // columns of the lists
  k             : u32,  // columns used by the graph, the point itself included
  offset        : u32,  // first point of the dispatch
  conversion    : u32,  // from stored values to distances: 0 none, 1 sqrt, 2 half
  goal          : f32,  // log2(k)
  local_index   : u32,  // localConnectivity = local_index + interpolation
  interpolation : f32,
  interpolates  : u32,
  local_connectivity : f32,
  cutoff        : f32,  // links at or beyond this distance are dropped
  mix_ratio     : f32,
  threshold     : f32,  // edges with less weight are pruned
  max_weight    : f32,
  epochs        : f32,
  negative_rate : f32,
  salt          : u32,
}

struct Stats {
  max_weight    : atomic<u32>,  // bits; they order like the positive floats
  far           : atomic<u32>,  // list entries whose distance needs a recheck
  strength_rows : atomic<u32>,  // points each pass has completed
  combine_rows  : atomic<u32>,
}

@group(0) @binding(0)  var<uniform>             P         : Params;
@group(0) @binding(1)  var<storage, read>       ids       : array<u32>;
@group(0) @binding(2)  var<storage, read>       distances : array<f32>;
@group(0) @binding(3)  var<storage, read_write> strength  : array<f32>;  // [n * k]
@group(0) @binding(4)  var<storage, read_write> stats     : Stats;
@group(0) @binding(5)  var<storage, read_write> head      : array<u32>;
@group(0) @binding(6)  var<storage, read_write> tail      : array<u32>;
@group(0) @binding(7)  var<storage, read_write> weights   : array<f32>;
@group(0) @binding(8)  var<storage, read_write> period    : array<f32>;
@group(0) @binding(9)  var<storage, read_write> next      : array<f32>;
@group(0) @binding(10) var<storage, read_write> next_negative : array<f32>;
@group(0) @binding(11) var<storage, read_write> seeds     : array<u32>;

// NN-descent leaves its "new link" flag in the high bit.
const INDEX = 0x7fffffffu;
// np.finfo(np.float32).max, as in fuzzy-set.ts.
const FLOAT32_MAX = 0x1.fffffep+127f;

fn distance_at(e: u32) -> f32 {
  let d = distances[e];
  switch P.conversion {
    case 1u: { return sqrt(d); }
    case 2u: { return 0.5 * d; }
    default: { return d; }
  }
}

// smoothKnnDist and membership of fuzzy-set.ts. The strengths buffer holds the
// row's distances past rho during the bisection, -1 for a dropped link.
@compute @workgroup_size(64)
fn strengths(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = gid.x + P.offset;
  if (q >= P.n) { return; }
  let row = q * P.width;
  let out = q * P.k;

  var non_zero = 0u;
  var sum = 0.0;
  var count = 0.0;
  var rho = 0.0;
  var largest = 0.0;
  for (var j = 0u; j < P.k; j++) {
    let d = distance_at(row + j);
    if (!(d < P.cutoff)) {
      strength[out + j] = -1.0;
      continue;
    }
    strength[out + j] = d;
    sum += d;
    count += 1.0;
    if (d > 0.0) {
      non_zero++;
      largest = max(largest, d);
      if (non_zero == P.local_index) { rho = d; }
      if (non_zero == P.local_index + 1u && P.interpolates != 0u) {
        rho += P.interpolation * (d - rho);
      }
    }
  }
  if (f32(non_zero) < P.local_connectivity) { rho = largest; }
  for (var j = 1u; j < P.k; j++) {
    let d = strength[out + j];
    if (d >= 0.0) { strength[out + j] = max(0.0, d - rho); }
  }

  var lo = 0.0;
  var hi = FLOAT32_MAX;
  var sigma = 1.0;
  for (var i = 0u; i < 64u; i++) {
    var total = 0.0;
    for (var j = 1u; j < P.k; j++) {
      let d = strength[out + j];
      if (d > 0.0) {
        total += exp(-(d / sigma));
      } else if (d == 0.0) {
        total += 1.0;
      }
    }
    if (abs(total - P.goal) < 1e-5) { break; }
    if (total > P.goal) {
      hi = sigma;
      sigma = (lo + hi) / 2.0;
    } else {
      lo = sigma;
      if (hi >= FLOAT32_MAX) { sigma *= 2.0; } else { sigma = (lo + hi) / 2.0; }
    }
  }
  // With localConnectivity > 0, rho is 0 only if every kept distance is. All
  // strengths are then 1, so the CPU's floor for that case changes nothing.
  if (rho > 0.0) { sigma = max(sigma, 1e-3 * (sum / count)); }

  strength[out] = 0.0;
  for (var j = 1u; j < P.k; j++) {
    let d = strength[out + j];
    if (d > 0.0) {
      strength[out + j] = exp(-(d / sigma));
    } else {
      strength[out + j] = select(0.0, 1.0, d == 0.0);
    }
  }

  if (P.conversion == 2u) {
    // See searchDistances in knn.ts.
    var far = 0u;
    for (var j = 1u; j < P.width; j++) {
      if (distance_at(row + j) >= 2.0 - 1e-5) { far++; }
    }
    if (far > 0u) { atomicAdd(&stats.far, far); }
  }
  // A list always starts with its own point: this also detects lists that a
  // search never wrote.
  if ((ids[row] & INDEX) == q) { atomicAdd(&stats.strength_rows, 1u); }
}

fn combined(p: f32, q: f32) -> f32 {
  let both = p * q;
  if (P.mix_ratio == 0.0) { return both; }
  let either = (p + q) - both;
  if (P.mix_ratio == 1.0) { return either; }
  return P.mix_ratio * either + (1.0 - P.mix_ratio) * both;
}

@compute @workgroup_size(64)
fn combine(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = gid.x + P.offset;
  if (q >= P.n) { return; }
  var largest = 0.0;
  for (var j = 1u; j < P.k; j++) {
    let c = ids[q * P.width + j] & INDEX;
    let own = strength[q * P.k + j];
    var reverse = 0.0;
    var mutual = false;
    var weight = 0.0;
    if (c < P.n && c != q) {
      for (var i = 1u; i < P.k; i++) {
        if ((ids[c * P.width + i] & INDEX) == q) {
          reverse = strength[c * P.k + i];
          mutual = true;
          break;
        }
      }
      weight = combined(select(reverse, own, q < c), select(own, reverse, q < c));
    }
    largest = max(largest, weight);
    let slot = 2u * (q * (P.k - 1u) + j - 1u);
    head[slot] = q;
    tail[slot] = min(c, P.n - 1u);
    weights[slot] = weight;
    head[slot + 1u] = min(c, P.n - 1u);
    tail[slot + 1u] = q;
    weights[slot + 1u] = select(weight, 0.0, mutual);
  }
  atomicMax(&stats.max_weight, bitcast<u32>(largest));
  atomicAdd(&stats.combine_rows, 1u);
}

// murmur3's finalizer.
fn scramble(value: u32) -> u32 {
  var x = value;
  x = (x ^ (x >> 16u)) * 0x85ebca6bu;
  x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
  return x ^ (x >> 16u);
}

// pruneGraph and computeEpochsPerSample of umap.ts.
@compute @workgroup_size(64)
fn schedule(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = gid.x + P.offset;
  if (q >= P.n) { return; }
  let slots = 2u * (P.k - 1u);
  for (var e = q * slots; e < (q + 1u) * slots; e++) {
    let weight = weights[e];
    var eps = -1.0;
    if (weight > 0.0 && weight >= P.threshold) {
      // Division may round: the heaviest edges must fire in every epoch.
      eps = select(P.epochs / (P.epochs * (weight / P.max_weight)), 1.0, weight == P.max_weight);
    }
    period[e] = eps;
    next[e] = eps;
    next_negative[e] = select(0.0, eps / P.negative_rate, P.negative_rate > 0.0);
    // The two directions of an edge need unrelated negative samples.
    seeds[e] = scramble(scramble(scramble(P.salt ^ 0x9e3779b1u) + head[e]) + tail[e]);
  }
}
