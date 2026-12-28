/** Colour of every tile of a synthetic picture whose parts move with `t`. */
export function picture(width: number, height: number, t: number, dim = 3): Float32Array {
  const out = new Float32Array(width * height * dim);
  let noise = 12345 + t * 7919;
  for (let y = 0, o = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const u = x / width;
      const v = y / height;
      const inside = Math.hypot(u - 0.5 - 0.2 * Math.sin(t / 7), v - 0.5) < 0.22;
      for (let d = 0; d < dim; d++, o++) {
        noise = (Math.imul(noise, 1664525) + 1013904223) | 0;
        const wall = 0.45 + 0.25 * u * Math.cos(d) + 0.15 * v * Math.sin(2 * d + 1);
        const face =
          0.6 - 0.12 * d + 0.12 * Math.sin(9 * (u - 0.2 * Math.sin(t / 7)) + d) * Math.cos(7 * v);
        out[o] = (inside ? face : wall) + (0.02 * noise) / 2 ** 32;
      }
    }
  }
  return out;
}
