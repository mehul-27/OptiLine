import { adaptivePathCurvature, type CurvatureSample } from "./adaptiveCurvature.ts";
import type { LineStrategy } from "./lineStrategies.ts";
import type { CornerMemory } from "./driverTraining.ts";

type Style = Exclude<LineStrategy, "centreline" | "adaptive">;
// The lag moves the preferred apex along the direction of travel. A larger
// distance penalty favours inside lines over maintaining a large turn radius.
const objectives: Record<Style, { width: number; lag: number; distance: number }> = {
  "smooth-arc": { width: 2.9, lag: 0, distance: 0.00010 },
  "wide-entry": { width: 3.95, lag: 3, distance: 0.0001 },
  "early-apex": { width: 3.7, lag: -7, distance: 0.00015 },
  "late-apex": { width: 3.7, lag: 8, distance: 0.00012 },
  "short-line": { width: 3.4, lag: 0, distance: 0.0016 },
};

function sample(values: ArrayLike<number>, index: number) {
  const i = Math.floor(index);
  const a = (i % values.length + values.length) % values.length;
  return values[a] + (values[(a + 1) % values.length] - values[a]) * (index - i);
}

/**
 * Projected optimization on a uniform distance grid. For a small left-normal
 * offset d, curvature is approximately k + d'' + k²d. Penalize its square,
 * changes of lateral position and extra path length (d'²/2 - k d).
 * The actual path curvature and speed envelope are recomputed after solving.
 */
export function optimizeOffsets(source: CurvatureSample[], strategy: Exclude<LineStrategy, "centreline">,
  memory: CornerMemory, halfWidth = 6, trackingReserve = 0): number[] {
  const length = source.at(-1)!.s;
  const n = Math.max(16, Math.ceil(length / 6));
  const h = length / n;
  // Retain a tracking allowance even on narrow circuits. Longer vehicles
  // need extra room as the front sweeps across the turn from the rear axle.
  const usable = Math.max(0, halfWidth - 2.4 - trackingReserve);
  const widthScale = Math.min(1, usable / 3.6);
  const curvature = adaptivePathCurvature(source);
  const k = new Float64Array(n);
  let segment = 0;
  for (let i = 0; i < n; i++) {
    const s = i * h;
    while (segment + 2 < source.length && source[segment + 1].s < s) segment++;
    const span = source[segment + 1].s - source[segment].s;
    k[i] = sample(curvature, segment + (s - source[segment].s) / Math.max(span, 1e-6));
  }
  const target = new Float64Array(n), limit = new Float64Array(n);
  const diagonal = new Float64Array(n), distance = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const base = objectives[strategy === "adaptive" ? "smooth-arc" : strategy];
    let {width, lag, distance: penalty} = base;
    if (strategy === "adaptive") {
      let total = 0;
      let w = 0, l = 0, p = 0;
      for (const m of memory) {
        if (!m.lineStyle || m.lineStyle === "adaptive" || m.lineStyle === "centreline") continue;
        const gap = Math.abs(m.centerM - i * h);
        const phase = Math.min(gap, length - gap) / (2 * m.halfWidthM);
        if (phase >= 1) continue;
        const weight = 0.5 + 0.5 * Math.cos(Math.PI * phase);
        const local = objectives[m.lineStyle];
        w += weight * local.width;
        l += weight * local.lag;
        p += weight * local.distance;
        total += weight;
      }
      const rest = Math.max(0, 1 - total);
      width = (w + width * rest) / (total + rest);
      lag = (l + lag * rest) / (total + rest);
      penalty = (p + penalty * rest) / (total + rest);
    }
    // Smooth curvature noise over a physical distance, irrespective of map density.
    const at = i - lag / h;
    target[i] = (sample(k, at - 1) + 2 * sample(k, at) + sample(k, at + 1)) * 0.25 * h * h;
    diagonal[i] = -2 + Math.min(0.25, (h * k[i]) ** 2);
    distance[i] = penalty * h * h;
    limit[i] = Math.max(0, Math.min(width * widthScale, halfWidth - 1.3, 0.22 / Math.max(0.001, Math.abs(k[i]))));
  }

  // Pin the timing gate to the common starting pose. All other points are
  // coupled around the lap, including straights and consecutive opposite turns.
  limit[0] = limit[1] = limit[n - 1] = 0;
  const offset = new Float64Array(n), y = new Float64Array(n), residual = new Float64Array(n);
  const next = new Float64Array(n);
  for (let pass = 0; pass < 240; pass++) {
    for (let i = 0; i < n; i++) {
      residual[i] = target[i] + y[(i + n - 1) % n] + diagonal[i] * y[i] + y[(i + 1) % n];
    }
    const momentum = pass / (pass + 3);
    for (let i = 0; i < n; i++) {
      const prev = (i + n - 1) % n, after = (i + 1) % n;
      const gradient = residual[prev] + diagonal[i] * residual[i] + residual[after]
        + (0.05 + distance[i]) * (y[i] - y[prev]) + (0.05 + distance[after]) * (y[i] - y[after])
        - distance[i] * k[i] * h * h;
      const value = Math.max(-limit[i], Math.min(limit[i], y[i] - gradient / 18));
      next[i] = value + momentum * (value - offset[i]);
      offset[i] = value;
    }
    y.set(next);
  }
  // Periodic cubic B-spline stays inside the local control-point envelope.
  return source.slice(0, -1).map(({s}) => {
    const j = Math.floor(s / h), t = s / h - j;
    return ((1 - t) ** 3 * sample(offset, j - 1) + (4 - 6*t*t + 3*t**3) * sample(offset, j)
      + (1 + 3*t + 3*t*t - 3*t**3) * sample(offset, j + 1) + t**3 * sample(offset, j + 2)) / 6;
  });
}
