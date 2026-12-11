import { adaptivePathCurvature } from "./adaptiveCurvature.ts";
import type { Point, SandboxFixture } from "./sandboxSimulation.ts";

export interface CircuitGeometry {
  /** Ordered, closed-loop circuit centreline in metres. Do not repeat the first point. */
  points: readonly Point[];
}

export interface CircuitFixtureOptions {
  trackId: string;
  halfWidthM?: number;
  sampleSpacingM?: number;
  seed?: number;
}

const distance = (a: Point, b: Point) => Math.hypot(b[0] - a[0], b[1] - a[1]);
const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));

function signedArea(points: readonly Point[]): number {
  return points.reduce((area, point, i) => {
    const next = points[(i + 1) % points.length];
    return area + point[0] * next[1] - next[0] * point[1];
  }, 0) / 2;
}

function cleanPoints(input: readonly Point[]): Point[] {
  if (!Array.isArray(input) || input.length < 8) {
    throw new RangeError("A circuit centreline requires at least eight points");
  }
  const points: Point[] = [];
  for (const point of input) {
    if (!Array.isArray(point) || point.length !== 2 || !point.every(Number.isFinite)) {
      throw new TypeError("Circuit points must be finite [x, y] pairs in metres");
    }
    const next: Point = [point[0], point[1]];
    if (!points.length || distance(points.at(-1)!, next) >= 0.02) points.push(next);
  }
  if (points.length > 3 && distance(points[0], points.at(-1)!) < 0.02) points.pop();
  if (points.length < 8) throw new RangeError("Circuit centreline has too few distinct points");
  const length = points.reduce((sum, point, i) => sum + distance(point, points[(i + 1) % points.length]), 0);
  if (!(length > 500) || !(length < 100_000)) {
    throw new RangeError("Circuit length must be between 0.5 and 100 km");
  }
  if (Math.abs(signedArea(points)) < length * length * 1e-6) {
    throw new RangeError("Circuit centreline must enclose a non-zero area");
  }
  return points;
}

function resampleClosed(points: readonly Point[], spacingM: number): { points: Point[]; length: number } {
  const lengths = points.map((point, i) => distance(point, points[(i + 1) % points.length]));
  const cumulative = [0];
  for (const length of lengths) cumulative.push(cumulative.at(-1)! + length);
  const total = cumulative.at(-1)!;
  const count = clamp(Math.ceil(total / spacingM), 128, 2400);
  const samples: Point[] = [];
  let segment = 0;
  for (let i = 0; i < count; i++) {
    const target = total * i / count;
    while (segment < lengths.length - 1 && cumulative[segment + 1] <= target) segment += 1;
    const fraction = (target - cumulative[segment]) / lengths[segment];
    const a = points[segment];
    const b = points[(segment + 1) % points.length];
    samples.push([a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction]);
  }
  // Keep the source length while compensating for the shorter chords
  // introduced by resampling. Projection and planning share the same arc.
  const measured = samples.reduce((sum, point, i) => sum + distance(point, samples[(i + 1) % count]), 0);
  const scale = total / measured;
  return { points: samples.map(([x, y]) => [x * scale, y * scale]), length: total };
}

/** Offset the centreline by the local miter intersection, with a bounded miter at acute bends. */
function offsetRail(points: readonly Point[], halfWidthM: number, side: 1 | -1): Point[] {
  return points.map((point, i) => {
    const previous = points[(i - 1 + points.length) % points.length];
    const next = points[(i + 1) % points.length];
    const beforeLength = distance(previous, point) || 1;
    const afterLength = distance(point, next) || 1;
    const before: Point = [(point[0] - previous[0]) / beforeLength, (point[1] - previous[1]) / beforeLength];
    const after: Point = [(next[0] - point[0]) / afterLength, (next[1] - point[1]) / afterLength];
    const n1: Point = [-before[1] * side, before[0] * side];
    const n2: Point = [-after[1] * side, after[0] * side];
    let nx = n1[0] + n2[0];
    let ny = n1[1] + n2[1];
    const magnitude = Math.hypot(nx, ny);
    if (magnitude < 1e-6) { nx = n2[0]; ny = n2[1]; }
    else { nx /= magnitude; ny /= magnitude; }
    const denominator = Math.max(0.35, nx * n2[0] + ny * n2[1]);
    const miter = Math.min(halfWidthM / denominator, halfWidthM * 2.5);
    return [point[0] + nx * miter, point[1] + ny * miter] as Point;
  });
}

/**
 * Build a planar, constant-width replay/simulation fixture from a real circuit
 * centreline. Vehicle and setup data are copied from the project's Silverstone
 * fixture so every track uses the same, explicit car models.
 */
export function buildCircuitFixture(
  geometry: CircuitGeometry,
  baseFixture: SandboxFixture,
  options: CircuitFixtureOptions,
): SandboxFixture {
  if (!options.trackId || options.trackId.length > 80) throw new TypeError("A short trackId is required");
  const halfWidthM = options.halfWidthM ?? 6;
  const sampleSpacingM = options.sampleSpacingM ?? 8;
  if (!(Number.isFinite(halfWidthM) && halfWidthM >= 3 && halfWidthM <= 15)) {
    throw new RangeError("Track half width must be between 3 and 15 metres");
  }
  if (!(Number.isFinite(sampleSpacingM) && sampleSpacingM >= 2 && sampleSpacingM <= 30)) {
    throw new RangeError("Circuit sample spacing must be between 2 and 30 metres");
  }
  const source = cleanPoints(geometry.points);
  const { points, length } = resampleClosed(source, sampleSpacingM);
  const area = signedArea(points);
  if (Math.sign(area) === 0) throw new RangeError("Circuit winding could not be determined");
  const drivingSide: 1 | -1 = area > 0 ? 1 : -1;
  const left = offsetRail(points, halfWidthM, 1);
  const right = offsetRail(points, halfWidthM, -1);
  const inner = drivingSide > 0 ? left : right;
  const outerForward = drivingSide > 0 ? right : left;
  // Boundary samples pair across the road at equal centreline distance. The
  // map derives the centre by reversing the outer ring while preserving seam 0.
  const outer = Array.from({ length: outerForward.length }, (_, i) => outerForward[(outerForward.length - i) % outerForward.length]);
  const tangent: Point = [
    points[1][0] - points[0][0], points[1][1] - points[0][1],
  ];
  const tangentLength = Math.hypot(...tangent);
  const forward: Point = [tangent[0] / tangentLength, tangent[1] / tangentLength];
  const arc = [0];
  for (let i = 1; i < points.length; i++) arc.push(arc[i - 1] + distance(points[i - 1], points[i]));
  const path = points.map(([x, y], i) => ({ x, y, s: arc[i] }));
  path.push({ ...path[0], s: length });
  const bends = adaptivePathCurvature(path);
  const baselineSamples = path.map((sample, i) => ({ ...sample, curvature: bends[i] }));
  const vehiclePreset = baseFixture.vehiclePresets?.["mazda-mx5-2024-sport"];
  const rollingStart = vehiclePreset?.rollingStartSpeedMps ?? baseFixture.initialState.speed;
  const startSpeed = Math.min(rollingStart, 12);
  const baseLength = baseFixture.baselinePath.samples.at(-1)?.s ?? length;
  const fixture: SandboxFixture = {
    ...baseFixture,
    golden: undefined,
    trackId: options.trackId,
    seed: options.seed ?? baseFixture.seed,
    maxSteps: Math.ceil(baseFixture.maxSteps * length / baseLength * 1.5),
    track: {
      outer,
      inner,
      halfWidthM,
      gate: { line: [inner[0], outer[0]], forward },
    },
    centerline: { points, curvature: bends.slice(0, -1) },
    baselinePath: { samples: baselineSamples },
    initialState: {
      x: points[0][0], y: points[0][1],
      heading: Math.atan2(forward[1], forward[0]), speed: startSpeed,
    },
  };
  return fixture;
}
