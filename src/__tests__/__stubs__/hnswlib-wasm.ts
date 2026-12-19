// Stub for hnswlib-wasm used during unit tests (no WASM available in Node)
export const loadHnswlib = async () => {
  throw new Error('hnswlib-wasm stub');
};
