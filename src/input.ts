/**
 * Input accepted by `fit()` / `transform()`:
 * - `number[][]` — one array per point
 * - `Float32Array[]` — one typed array per point
 * - `{ data, dim }` — a single flat row-major `Float32Array` holding
 *   `data.length / dim` points (no per-row allocation or copying)
 */
export type UMAPInput = number[][] | Float32Array[] | { data: Float32Array; dim: number };

/** One point per entry; typed-array rows are views, never copies. */
export type VectorRows = number[][] | Float32Array[];

/** Largest float32 value. @internal */
export const FLT_MAX = 3.4028234663852886e38;

export interface NormalizedInput {
  rows: VectorRows;
  flat?: Float32Array;
  n: number;
  dim: number;
}

/**
 * Validate `input` and return it as a list of rows.
 *
 * Throws a descriptive error for empty input, zero-length or ragged rows,
 * non-finite values or values beyond the float32 range, and (when `expectedDim` is given) a dimensionality
 * mismatch with the data the model was fitted on.
 */
export function normalizeInput(
  input: UMAPInput,
  what: string,
  expectedDim?: number
): NormalizedInput {
  let rows: VectorRows;
  let dim: number;

  if (Array.isArray(input)) {
    if (input.length === 0) {
      throw new Error(`${what}: input is empty`);
    }
    rows = input;
    const first = input[0];
    if (!Array.isArray(first) && !(first instanceof Float32Array)) {
      throw new Error(`${what}: each point must be a number[] or Float32Array`);
    }
    dim = first.length;
    if (dim === 0) {
      throw new Error(`${what}: points must have at least one dimension`);
    }
    for (let i = 0; i < input.length; i++) {
      const row = input[i];
      if (!row || row.length !== dim) {
        throw new Error(
          `${what}: point ${i} has ${row ? row.length : 0} dimensions, expected ${dim}`
        );
      }
      for (let d = 0; d < dim; d++) {
        const v = row[d];
        if (!Number.isFinite(v)) {
          throw new Error(`${what}: point ${i} has a non-finite value at dimension ${d}`);
        }
        // The data is processed as float32, like umap-learn does.
        if (Math.abs(v) > FLT_MAX) {
          throw new Error(
            `${what}: point ${i} has a value outside the float32 range at dimension ${d}`
          );
        }
      }
    }
  } else if (input && input.data instanceof Float32Array) {
    const { data } = input;
    dim = input.dim;
    if (!Number.isInteger(dim) || dim <= 0) {
      throw new Error(`${what}: dim must be a positive integer, got ${dim}`);
    }
    if (data.length === 0) {
      throw new Error(`${what}: input is empty`);
    }
    if (data.length % dim !== 0) {
      throw new Error(`${what}: data length ${data.length} is not a multiple of dim ${dim}`);
    }
    for (let i = 0; i < data.length; i++) {
      if (!Number.isFinite(data[i])) {
        throw new Error(
          `${what}: point ${Math.floor(i / dim)} has a non-finite value at dimension ${i % dim}`
        );
      }
    }
    const n = data.length / dim;
    if (expectedDim !== undefined && dim !== expectedDim) {
      throw new Error(
        `${what}: points have ${dim} dimensions but the model was fitted on ${expectedDim}`
      );
    }
    // The training and query paths consume the flat matrix directly.
    return {
      flat: data,
      n,
      dim,
      get rows() {
        if (!rows) {
          rows = new Array<Float32Array>(n);
          for (let i = 0; i < n; i++) rows[i] = data.subarray(i * dim, (i + 1) * dim);
        }
        return rows;
      },
    };
  } else {
    throw new Error(`${what}: expected number[][], Float32Array[] or { data: Float32Array, dim }`);
  }

  if (expectedDim !== undefined && dim !== expectedDim) {
    throw new Error(
      `${what}: points have ${dim} dimensions but the model was fitted on ${expectedDim}`
    );
  }

  return { rows, n: rows.length, dim };
}
