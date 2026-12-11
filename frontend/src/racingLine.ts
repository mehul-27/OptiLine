import type { Frame, Replay, Run } from "./ReplayPlayer";

export type Point = readonly [number, number];
export type RunKey = "a" | "b";
export type PathSample = {
  x: number;
  y: number;
  distanceM: number;
  timeS: number;
  speedMps: number;
  brake: number;
  /** Signed cross-track distance; positive is to the vehicle's left. */
  lateralOffsetM: number;
  /** Positive centreline distance to the track edge on each side. */
  leftEdgeM: number;
  rightEdgeM: number;
  clearanceM: number;
  /** Populated for the representative apex sample of each corner. */
  insideClearanceM?: number;
  insideEdgePoint?: Point;
};
export type CornerWindow = {
  index: number;
  label: string;
  direction: "left" | "right";
  startDistanceM: number;
  endDistanceM: number;
  entry: Point;
  apex: Point;
  exit: Point;
  /** Track-surface polygon from left edge entry-to-exit and right edge exit-to-entry. */
  surface: Point[];
  bounds: { minX: number; minY: number; maxX: number; maxY: number };
  apexByRun: Partial<Record<RunKey, PathSample>>;
  samplesByRun: Partial<Record<RunKey, PathSample[]>>;
};
export type RacingLineAnalysis = {
  trackLengthM: number;
  lineByRun: Partial<Record<RunKey, PathSample[]>>;
  corners: CornerWindow[];
};

type RefPoint = { x: number; y: number; s: number; leftWidth: number; rightWidth: number; leftX: number; leftY: number; rightX: number; rightY: number; tangentX: number; tangentY: number; curvature: number };
type CornerCandidate = { start: number; end: number; sign: number };

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));
const distance = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const wrapDistance = (s: number, length: number) => ((s % length) + length) % length;

function makeReference(replay: Replay): RefPoint[] {
  const { outer, inner } = replay.track;
  const count = Math.min(outer.length, inner.length);
  // Track boundaries are closed loops and commonly serialized in opposite winding order.
  // They share the start/finish seam; reverse the outer ring so paired samples are cross-sections.
  const outerAligned = Array.from({ length: count }, (_, i) => outer[(count - i) % count]);
  const innerAligned = Array.from({ length: count }, (_, i) => inner[i]);
  const centre = Array.from({ length: count }, (_, i) => [
    (outerAligned[i][0] + innerAligned[i][0]) / 2,
    (outerAligned[i][1] + innerAligned[i][1]) / 2,
  ] as const);
  const s = new Array<number>(count).fill(0);
  for (let i = 1; i < count; i += 1) s[i] = s[i - 1] + distance(centre[i - 1], centre[i]);
  const measuredLength = s[count - 1] + distance(centre[count - 1], centre[0]);
  const scale = measuredLength > 0 ? replay.lengthM / measuredLength : 1;
  const refs: RefPoint[] = centre.map(([x, y], i) => {
    const left = outerAligned[i];
    const right = innerAligned[i];
    const dx = centre[(i + 1) % count][0] - centre[(i - 1 + count) % count][0];
    const dy = centre[(i + 1) % count][1] - centre[(i - 1 + count) % count][1];
    const mag = Math.hypot(dx, dy) || 1;
    const nx = -dy / mag;
    const ny = dx / mag;
    const leftProjection = (left[0] - x) * nx + (left[1] - y) * ny;
    const rightProjection = (right[0] - x) * nx + (right[1] - y) * ny;
    const leftEdge = leftProjection >= rightProjection ? left : right;
    const rightEdge = leftProjection < rightProjection ? left : right;
    const leftDistance = Math.max(0, Math.max(leftProjection, rightProjection));
    const rightDistance = Math.max(0, -Math.min(leftProjection, rightProjection));
    return {
      x, y, s: s[i] * scale,
      leftWidth: leftDistance, rightWidth: rightDistance, curvature: 0,
      leftX: leftEdge[0], leftY: leftEdge[1], rightX: rightEdge[0], rightY: rightEdge[1],
      tangentX: dx / mag, tangentY: dy / mag,
    };
  });
  // Estimate signed curvature from tangents separated by several samples to suppress mapping noise.
  const radius = Math.max(2, Math.round(count / 260));
  for (let i = 0; i < count; i += 1) {
    const before = centre[(i - radius + count) % count];
    const here = centre[i];
    const after = centre[(i + radius) % count];
    const h1 = Math.atan2(here[1] - before[1], here[0] - before[0]);
    const h2 = Math.atan2(after[1] - here[1], after[0] - here[0]);
    const dh = Math.atan2(Math.sin(h2 - h1), Math.cos(h2 - h1));
    const ds = distance(before, here) + distance(here, after);
    refs[i].curvature = ds > 0 ? dh / ds : 0;
  }
  return refs;
}

function referenceAt(refs: RefPoint[], distanceM: number, length: number): RefPoint {
  const s = wrapDistance(distanceM, length);
  let lo = 0;
  let hi = refs.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (refs[mid].s < s) lo = mid + 1;
    else hi = mid;
  }
  const closingSegment = s > refs[refs.length - 1].s;
  const after = refs[closingSegment ? 0 : lo];
  const before = refs[closingSegment ? refs.length - 1 : (lo - 1 + refs.length) % refs.length];
  const beforeS = !closingSegment && lo === 0 ? before.s - length : before.s;
  const afterS = closingSegment ? after.s + length : after.s;
  const ratio = clamp((s - beforeS) / Math.max(1e-6, afterS - beforeS), 0, 1);
  const lerp = (a: number, b: number) => a + (b - a) * ratio;
  return {
    x: lerp(before.x, after.x), y: lerp(before.y, after.y), s,
    leftWidth: lerp(before.leftWidth, after.leftWidth), rightWidth: lerp(before.rightWidth, after.rightWidth),
    leftX: lerp(before.leftX, after.leftX), leftY: lerp(before.leftY, after.leftY),
    rightX: lerp(before.rightX, after.rightX), rightY: lerp(before.rightY, after.rightY),
    tangentX: lerp(before.tangentX, after.tangentX), tangentY: lerp(before.tangentY, after.tangentY),
    curvature: lerp(before.curvature, after.curvature),
  };
}

function detectCorners(refs: RefPoint[], length: number): CornerCandidate[] {
  // Smooth the curvature field across neighbouring samples; only sustained bends become corners.
  const width = Math.max(3, Math.round(refs.length / 180));
  const smoothed = refs.map((_, i) => {
    let sum = 0;
    for (let j = -width; j <= width; j += 1) sum += refs[(i + j + refs.length) % refs.length].curvature;
    return sum / (width * 2 + 1);
  });
  const threshold = 0.00065;
  const flags = smoothed.map((k) => Math.abs(k) >= threshold ? Math.sign(k) : 0);
  const raw: CornerCandidate[] = [];
  let start = -1;
  let sign = 0;
  for (let i = 0; i <= flags.length; i += 1) {
    const current = i < flags.length ? flags[i] : 0;
    if (start >= 0 && current !== sign) {
      const from = refs[start].s;
      const to = i < refs.length ? refs[i].s : length;
      if (to - from >= 22) raw.push({ start: from, end: to, sign });
      start = -1;
    }
    if (current !== 0 && start < 0) { start = i; sign = current; }
  }
  const merged: CornerCandidate[] = [];
  for (const candidate of raw) {
    const previous = merged[merged.length - 1];
    if (previous && previous.sign === candidate.sign && candidate.start - previous.end < 24) previous.end = candidate.end;
    else merged.push({ ...candidate });
  }
  // Join a same-direction bend spanning the start/finish seam.
  if (merged.length > 1) {
    const first = merged[0];
    const last = merged[merged.length - 1];
    if (first.sign === last.sign && first.start + length - last.end < 24) {
      first.start = last.start;
      first.end = first.end + length;
      merged.pop();
    }
  }
  return merged;
}

function makeSamples(run: Run, refs: RefPoint[], length: number): PathSample[] {
  return run.frames.map((frame: Frame) => {
    const [time, x, y, , speed, , brake, progress] = frame;
    const reference = referenceAt(refs, progress, length);
    const tangentMagnitude = Math.hypot(reference.tangentX, reference.tangentY) || 1;
    const tangentX = reference.tangentX / tangentMagnitude;
    const tangentY = reference.tangentY / tangentMagnitude;
    const lateralOffsetM = (x - reference.x) * -tangentY + (y - reference.y) * tangentX;
    return {
      x, y, distanceM: progress, timeS: time, speedMps: speed, brake: brake ?? 0,
      lateralOffsetM, leftEdgeM: reference.leftWidth, rightEdgeM: reference.rightWidth,
      clearanceM: Math.min(reference.leftWidth - lateralOffsetM, reference.rightWidth + lateralOffsetM),
    };
  });
}

function interpolatePoint(refs: RefPoint[], s: number, length: number): Point {
  const ref = referenceAt(refs, s, length);
  return [ref.x, ref.y];
}

/**
 * Extracts recorded racing lines, track-relative lateral position, and generic corner windows.
 * Corners come from track centreline curvature; the visual apex is the recorded sample nearest
 * the inside boundary in that window. It is a replay marker, not a tyre-contact calculation.
 */
export function analyzeRacingLine(
  replay: Replay,
  runs: Partial<Record<RunKey, Run>>,
): RacingLineAnalysis {
  const length = Math.max(1, replay.lengthM);
  if (Math.min(replay.track.outer.length, replay.track.inner.length) < 3) {
    return { trackLengthM: length, lineByRun: {}, corners: [] };
  }
  const refs = makeReference(replay);
  const lineByRun: Partial<Record<RunKey, PathSample[]>> = {};
  for (const key of ["a", "b"] as const) if (runs[key]) lineByRun[key] = makeSamples(runs[key]!, refs, length);
  const candidates = detectCorners(refs, length);
  const corners: CornerWindow[] = candidates.map((candidate, index) => {
    const midpoint = (candidate.start + candidate.end) / 2;
    const cornerRefs = refs.filter((ref) => wrapDistance(ref.s - candidate.start, length) <= candidate.end - candidate.start);
    const apexRef = cornerRefs.reduce((best, ref) => Math.abs(ref.curvature) > Math.abs(best.curvature) ? ref : best,
      cornerRefs[0] ?? referenceAt(refs, midpoint, length));
    const apexDistanceM = wrapDistance(apexRef.s, length);
    // Bound each corner from its own interval, not a whole-lap extreme.
    const relevantRefs = refs.filter((ref) => {
      const d = wrapDistance(ref.s - candidate.start, length);
      const span = candidate.end - candidate.start;
      return d <= span;
    });
    const geometry = relevantRefs.length ? relevantRefs : [referenceAt(refs, midpoint, length)];
    // Use cross-sections from the track reference to make an exact road-width hit target.
    // Candidate distances may extend beyond `length` when a corner crosses start/finish.
    const span = candidate.end - candidate.start;
    const surfaceDistances = [candidate.start,
      ...refs.map((ref) => ({ distance: ref.s, offset: wrapDistance(ref.s - candidate.start, length) }))
        .filter(({ offset }) => offset > 1e-6 && offset < span - 1e-6)
        .sort((a, b) => a.offset - b.offset)
        .map(({ distance }) => distance),
      candidate.end];
    const surfaceRefs = surfaceDistances.map((distanceM) => referenceAt(refs, distanceM, length));
    const surface: Point[] = [
      ...surfaceRefs.map((ref) => [ref.leftX, ref.leftY] as const),
      ...surfaceRefs.slice().reverse().map((ref) => [ref.rightX, ref.rightY] as const),
    ];
    const xs = geometry.flatMap((ref) => [ref.x, ref.leftX, ref.rightX]);
    const ys = geometry.flatMap((ref) => [ref.y, ref.leftY, ref.rightY]);
    const margin = Math.max(12, ...geometry.map((ref) => Math.max(ref.leftWidth, ref.rightWidth) * 1.6));
    const apexByRun: Partial<Record<RunKey, PathSample>> = {};
    const samplesByRun: Partial<Record<RunKey, PathSample[]>> = {};
    for (const key of ["a", "b"] as const) {
      const samples = lineByRun[key];
      if (!samples) continue;
      const selected = samples.filter((sample) => {
        const d = wrapDistance(sample.distanceM - candidate.start, length);
        return d <= candidate.end - candidate.start;
      }).sort((a, b) => wrapDistance(a.distanceM - candidate.start, length) - wrapDistance(b.distanceM - candidate.start, length));
      samplesByRun[key] = selected;
      const inside = selected.reduce<PathSample | undefined>((best, sample) => {
        const ref = referenceAt(refs, sample.distanceM, length);
        const edgeX = candidate.sign > 0 ? ref.leftX : ref.rightX;
        const edgeY = candidate.sign > 0 ? ref.leftY : ref.rightY;
        const edgeDistance = Math.hypot(sample.x - edgeX, sample.y - edgeY);
        return !best || edgeDistance < (best.insideClearanceM ?? Infinity)
          ? { ...sample, insideClearanceM: edgeDistance, insideEdgePoint: [edgeX, edgeY] } : best;
      }, undefined);
      if (inside) apexByRun[key] = inside;
    }
    return {
      index: index + 1, label: `Turn ${index + 1}`, direction: candidate.sign > 0 ? "left" : "right",
      startDistanceM: wrapDistance(candidate.start, length), endDistanceM: wrapDistance(candidate.end, length),
      entry: interpolatePoint(refs, candidate.start, length), apex: interpolatePoint(refs, apexDistanceM, length),
      exit: interpolatePoint(refs, candidate.end, length),
      surface,
      bounds: { minX: Math.min(...xs) - margin, minY: Math.min(...ys) - margin, maxX: Math.max(...xs) + margin, maxY: Math.max(...ys) + margin },
      apexByRun, samplesByRun,
    };
  });
  return { trackLengthM: length, lineByRun, corners };
}
