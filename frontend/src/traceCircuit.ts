/** North-up path in a 320 by 160 plate, with the first vertex at the timing gate. */
export function traceCircuit(points: readonly (readonly [number, number])[]) {
  const xs = points.map(p => p[0]);
  const ys = points.map(p => p[1]);
  const left = Math.min(...xs);
  const right = Math.max(...xs);
  const top = Math.max(...ys);
  const bottom = Math.min(...ys);
  const scale = Math.min(300 / (right - left), 144 / (top - bottom));
  return points.map(([x, y], i) =>
    `${i ? "L" : "M"}${(160 + (x - (left + right) / 2) * scale).toFixed(1)} ${(80 - (y - (top + bottom) / 2) * scale).toFixed(1)}`
  ).join("") + "Z";
}
