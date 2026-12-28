/**
 * Exact GPU search of a training set: every distance against block pruning,
 * behind the limits of `useBlocks`. Run with `npm run bench:knn-blocks`.
 */
import { beforeAll, it } from 'vitest';
import { gpuKnn, packRows } from '../src/gpu/knn';
import { blockOrder, gpuBlockKnn } from '../src/gpu/knn-blocks';
import { getGPUDevice } from '../src/gpu/device';
import { installWebGPU, movingSurface, randomMatrix } from '../src/__tests__/test-helpers';
import { picture } from './picture';

beforeAll(installWebGPU);
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1];

it('compare', async () => {
  const device = (await getGPUDevice())!;
  const cases: [string, number, number, number, Float32Array][] = [];
  for (const k of [8, 15]) cases.push(['picture', 49152, 3, k, picture(256, 192, 3)]);
  for (const n of [1024, 2048, 4096, 8192, 19200])
    cases.push(['picture', n, 3, 15, picture(n / 16, 16, 3)]);
  for (const dim of [3, 6, 8, 12, 16]) {
    cases.push(['surface', 19200, dim, 15, movingSurface(3, 19200, dim)]);
    cases.push(['random', 19200, dim, 15, randomMatrix(19200, dim, 1)]);
  }
  cases.push(['equal', 49152, 3, 15, new Float32Array(49152 * 3)]);
  cases.push(['quantised', 49152, 3, 15, picture(256, 192, 3).map((v) => Math.round(v * 12))]);
  for (const [name, n, dim, k, data] of cases) {
    const all: number[] = [],
      pruned: number[] = [],
      sort: number[] = [];
    let bad = 0,
      ulps = 0;
    for (let r = 0; r < 4; r++) {
      const t0 = performance.now();
      const a = await gpuKnn(device, packRows(data, n, dim), k);
      const t1 = performance.now();
      const b = await gpuBlockKnn(device, data, n, dim, k, 'sqeuclidean', async () => {});
      const t2 = performance.now();
      await blockOrder(data, n, dim, 64, async () => {});
      const t3 = performance.now();
      if (r === 0) {
        for (let i = 0; i < n * k; i++)
          if (a.indices[i] !== b.indices[i] || a.dists[i] !== b.dists[i]) {
            bad++;
            ulps = Math.max(ulps, Math.abs(a.dists[i] / b.dists[i] - 1) * 2 ** 23);
          }
        continue;
      }
      all.push(t1 - t0);
      pruned.push(t2 - t1);
      sort.push(t3 - t2);
    }
    console.log(
      `>> ${name} n ${n} dim ${dim} k ${k}: all ${median(all).toFixed(1)} ms, blocks ${median(pruned).toFixed(1)} ms (sort ${median(sort).toFixed(1)}), differing entries ${bad}, ${ulps.toFixed(1)} ulp`
    );
  }
});
