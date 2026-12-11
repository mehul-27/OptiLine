export interface CurvatureSample {
  x: number;
  y: number;
  s: number;
}

const MIN_HALF_WINDOW_M = 8;
const MAX_HALF_WINDOW_M = 36;
const TURN_WINDOW_RAD = 0.16;
const EPSILON = 1e-8;

function wrapAngle(angle: number): number {
  return ((angle + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
}

function median(values: number[]): number {
  const ordered = [...values].sort((a, b) => a - b);
  return ordered[Math.floor(ordered.length / 2)] ?? 0;
}

/**
 * Estimate signed curvature from the local path geometry. The sampling distance
 * contracts in tight bends and grows on straights, with a turn-angle threshold
 * and distance bounds to limit coordinate noise and over-smoothing.
 * Samples describe a closed path and may include a duplicate endpoint.
 */
export function adaptivePathCurvature(samples: readonly CurvatureSample[]): number[] {
  if (samples.length < 4) throw new RangeError("Adaptive curvature requires at least three distinct path points");
  const hasDuplicateEndpoint = Math.hypot(
    samples[0].x - samples.at(-1)!.x,
    samples[0].y - samples.at(-1)!.y,
  ) < 1e-6;
  const count = hasDuplicateEndpoint ? samples.length - 1 : samples.length;
  if (count < 3) throw new RangeError("Adaptive curvature requires at least three distinct path points");
  const points = samples.slice(0, count);
  const closingLength = Math.hypot(samples[0].x - samples[count - 1].x, samples[0].y - samples[count - 1].y);
  const totalLength = hasDuplicateEndpoint ? samples.at(-1)!.s : samples.at(-1)!.s + closingLength;
  if (!(totalLength > 0) || !Number.isFinite(totalLength)) throw new RangeError("Path arc lengths must end at a positive finite distance");
  const segmentHeading = points.map((point, index) => {
    const next = points[(index + 1) % count];
    return Math.atan2(next.y - point.y, next.x - point.x);
  });
  const segmentLength = points.map((point, index) => {
    const next = points[(index + 1) % count];
    return Math.hypot(next.x - point.x, next.y - point.y);
  });
  const directionChange = points.map((_, index) => Math.abs(wrapAngle(
    segmentHeading[index] - segmentHeading[(index - 1 + count) % count],
  )));
  const distanceBetween = (from: number, to: number) => {
    const span = to - from;
    return span >= 0 ? span : span + totalLength;
  };
  const estimateAt = (index: number, halfWindow: number): number => {
    let beforeIndex = index;
    let afterIndex = index;
    let beforeS = samples[index].s;
    let afterS = beforeS;
    let leftTurn = 0;
    let rightTurn = 0;
    let leftDistance = 0;
    let rightDistance = 0;
    let leftGuard = 0;
    let rightGuard = 0;
    while (leftGuard < count - 1 && leftDistance < halfWindow) {
      leftDistance += segmentLength[(beforeIndex - 1 + count) % count];
      beforeIndex = (beforeIndex - 1 + count) % count;
      beforeS = samples[beforeIndex].s;
      leftTurn += directionChange[(beforeIndex + 1) % count];
      leftGuard += 1;
      if (leftDistance >= MIN_HALF_WINDOW_M && leftTurn >= TURN_WINDOW_RAD) break;
    }
    while (rightGuard < count - 1 && rightDistance < halfWindow) {
      rightDistance += segmentLength[afterIndex];
      rightTurn += directionChange[(afterIndex + 1) % count];
      afterIndex = (afterIndex + 1) % count;
      afterS = samples[afterIndex].s;
      rightGuard += 1;
      if (rightDistance >= MIN_HALF_WINDOW_M && rightTurn >= TURN_WINDOW_RAD) break;
    }
    const a = points[beforeIndex];
    const b = points[index];
    const c = points[afterIndex];
    const ab = Math.hypot(b.x - a.x, b.y - a.y);
    const bc = Math.hypot(c.x - b.x, c.y - b.y);
    const ca = Math.hypot(a.x - c.x, a.y - c.y);
    const cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    const denominator = ab * bc * ca;
    // Arc-length window is the reliable fallback around almost straight samples.
    if (denominator < EPSILON || Math.abs(cross) < EPSILON) {
      const chordA = Math.atan2(b.y - a.y, b.x - a.x);
      const chordB = Math.atan2(c.y - b.y, c.x - b.x);
      const span = distanceBetween(beforeS, afterS);
      return span > EPSILON ? wrapAngle(chordB - chordA) / span : 0;
    }
    return 2 * cross / denominator;
  };

  const raw = points.map((_, index) => {
    // Start at a moderate physical window, expand on straights, and contract
    // when a tighter bend accumulates enough heading change.
    const estimate = estimateAt(index, MAX_HALF_WINDOW_M);
    const impliedRadius = Math.abs(estimate) > EPSILON ? 1 / Math.abs(estimate) : Infinity;
    const adaptiveHalfWindow = Math.max(
      MIN_HALF_WINDOW_M,
      Math.min(MAX_HALF_WINDOW_M, Math.sqrt(Math.max(impliedRadius, 0) * 2.5)),
    );
    return estimateAt(index, adaptiveHalfWindow);
  });

  // A short median rejects isolated coordinate spikes without broadening bends.
  const filtered = raw.map((_, index) => median([
    raw[(index - 1 + count) % count], raw[index], raw[(index + 1) % count],
  ]));
  return hasDuplicateEndpoint ? [...filtered, filtered[0]] : filtered;
}
