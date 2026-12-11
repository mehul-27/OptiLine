export type Point = readonly [number, number];
export type ReplayFrame = [
  time: number, x: number, y: number, heading: number, speed: number,
  throttle: number, brake: number, progress: number, tyreUtilization?: number,
  frontLoadN?: number, rearLoadN?: number, downforceN?: number,
  frontLeftLoadN?: number, frontRightLoadN?: number, rearLeftLoadN?: number, rearRightLoadN?: number,
  frontLeftGrip?: number, frontRightGrip?: number, rearLeftGrip?: number, rearRightGrip?: number,
  gear?: number, engineRpm?: number,
];

import { axleNormalLoads, axleUtilization, blendState, dynamicGripStep, lowSpeedBlend, staticGripLateralAccel, wheelGripCapacityN, wheelNormalLoads, wheelUtilization, wheelbaseM, type DownforceConfig, type DoubleTrackConfig, type DynamicState, type GripConfig, type WheelValues } from "./sandboxDynamics.ts";
import { advancePowertrain, validatePowertrainConfig, type GearSetupId, type PowertrainConfig, type PowertrainState } from "./sandboxPowertrain.ts";
import type { CornerMemory, DriverTuning } from "./driverTraining.ts";
import { adaptivePathCurvature } from "./adaptiveCurvature.ts";
import { buildWheelSpeedProfile } from "./wheelPlanner.ts";
import type { LineStrategy } from "./lineStrategies.ts";

export interface SandboxFixture {
  /** Legacy is retained for historical Python snapshots and controlled comparisons. */
  planner?: "adaptive" | "legacy";
  schemaVersion: 1;
  trackId: string;
  seed: number;
  dtS: number;
  maxSteps: number;
  track: {
    halfWidthM?: number;
    outer: Point[];
    inner: Point[];
    gate: { line: [Point, Point]; forward: Point };
  };
  centerline: { points: Point[]; curvature: number[] };
  baselinePath: {
    samples: { x: number; y: number; s: number; curvature: number }[];
  };
  vehicle: {
    wheelbaseM: number;
    maxSteeringAngleRad: number;
    maxAccelerationMps2: number;
    maxBrakingMps2: number;
  };
  dynamicVehicle?: import("./sandboxDynamics").DynamicVehicleConfig;
  gripConfig?: GripConfig;
  gripPlannerReserveFraction?: number;
  downforceConfig?: DownforceConfig;
  doubleTrackConfig?: DoubleTrackConfig;
  powertrainConfig?: PowertrainConfig;
  vehiclePresets?: Record<string, SandboxVehiclePreset>;
  setups?: Record<string, RoadLoadConfig>;
  initialState: { x: number; y: number; heading: number; speed: number };
  golden?: unknown;
}

export interface SandboxVehiclePreset {
  schemaVersion: 1;
  carId: string;
  name: string;
  year: number;
  trim: string;
  sourceUrl: string;
  publishedSpecs: Record<string, unknown>;
  estimatedAssumptions: Record<string, unknown>;
  dynamicVehicle: import("./sandboxDynamics").DynamicVehicleConfig;
  gripConfig: GripConfig;
  downforceConfig: DownforceConfig;
  doubleTrackConfig: DoubleTrackConfig;
  powertrainConfig: PowertrainConfig;
  roadLoadConfig: RoadLoadConfig;
  driveForceRearFraction: number;
  peakPowerKw: number;
  defaultGripMu: number;
  referenceTopSpeedMps: number;
  referenceTopSpeedSourceUrl: string;
  tyreLoadSensitivitySourceUrl?: string;
  stockGearSetupId: GearSetupId;
  gripPlannerReserveFraction?: number;
  speedPlannerLookaheadM?: number;
  steeringLookaheadTimeS?: number;
  rollingStartSpeedMps?: number | null;
}

export interface RoadLoadConfig {
  schemaVersion: 1;
  massKg: number;
  gravityMps2: number;
  airDensityKgM3: number;
  dragCoefficient: number;
  frontalAreaM2: number;
  rollingResistanceCoefficient: number;
}

export interface SandboxRun {
  label: string;
  lineStrategy?: LineStrategy;
  outcome: "lap_complete" | "off_track" | "time_limit";
  lapTime: number | null;
  speedCapMps: number;
  setupId: string;
  gripMu?: number;
  downforceAreaM2?: number;
  fourWheel?: boolean;
  gearSetupId?: GearSetupId;
  carId?: string;
  carName?: string;
  ballastKg?: number;
  massKg?: number;
  incident?: {
    distanceM: number;
    cornerId: string;
    cornerName: string;
    speedKmh: number;
    targetSpeedKmh: number;
    brakePct: number;
    steeringPct: number;
    tyreUsePct: number;
    edgeM: number;
  };
  frames: ReplayFrame[];
}

export interface SimulationProgress {
  index: 0 | 1;
  fraction: number;
}

const LATERAL_ACCELERATION_MPS2 = 4;
const SPEED_GAIN_PER_S = 1.5;
const HEADING_GAIN = 0.8;
const LATERAL_GAIN_PER_S = 0.7;
const OBSERVATION_OFFSET_SCALE_M = 5;
const OBSERVATION_CURVATURE_SCALE_M = 10;
const PROGRESS_INTERVAL_STEPS = 250;
const GEOMETRY_EPSILON = 1e-10;

function replayFrame(t: number, x: number, y: number, heading: number, speed: number, throttle: number, brake: number, progress: number, utilization?: number, loads?: { frontLoadN: number; rearLoadN: number; totalDownforceN: number }, wheels?: WheelValues, wheelUtil?: WheelValues, gear?: number, engineRpm?: number): ReplayFrame {
  const base: ReplayFrame = [t, x, y, heading, speed, throttle, brake, progress];
  if (utilization !== undefined) base.push(utilization);
  if (loads) base.push(loads.frontLoadN, loads.rearLoadN, loads.totalDownforceN);
  if (wheels) base.push(...wheels);
  if (wheelUtil) base.push(...wheelUtil);
  if (gear !== undefined && engineRpm !== undefined) {
    base[20] = gear;
    base[21] = engineRpm;
  }
  return base;
}

interface ProjectedPoint {
  s: number;
  x: number;
  y: number;
  segment: number;
}

interface State {
  x: number;
  y: number;
  heading: number;
  speed: number;
  vx?: number;
  vy?: number;
  yawRate?: number;
}

function wrapAngle(value: number): number {
  return ((value + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
}

function positiveModulo(value: number, modulus: number): number {
  return ((value % modulus) + modulus) % modulus;
}

function interpolate(x: number, xs: number[], ys: number[]): number {
  let low = 0;
  let high = xs.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (xs[middle] <= x) low = middle;
    else high = middle;
  }
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  const fraction = (x - xs[low]) / (xs[high] - xs[low]);
  return ys[low] + fraction * (ys[high] - ys[low]);
}

function round(value: number, digits: number): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function cornerGripScale(cornerMemory: CornerMemory, length: number) {
  return function localGripScale(distanceM: number): number {
    return cornerMemory.reduce((scale, margin) => {
      const difference = Math.abs(distanceM - margin.centerM) % length;
      const distance = Math.min(difference, length - difference);
      if (distance >= margin.halfWidthM) return scale;
      const edgeFraction = Math.max(0, 1 - distance / margin.halfWidthM);
      const taper = edgeFraction * edgeFraction * (3 - 2 * edgeFraction);
      const candidate = 1 + (margin.speedScale - 1) * taper;
      if (candidate < 1) return Math.min(scale, candidate);
      return scale < 1 ? scale : Math.max(scale, candidate);
    }, 1);
  };
}

function buildSpeedProfile(fixture: SandboxFixture, speedCap: number, gripMu?: number, roadLoad?: RoadLoadConfig, downforce?: DownforceConfig, dynamicVehicle = fixture.dynamicVehicle, gripConfig = fixture.gripConfig, plannerReserveFraction = fixture.gripPlannerReserveFraction, cornerMemory: CornerMemory = []): number[] {
  const samples = fixture.baselinePath.samples;
  const count = samples.length - 1;
  const length = samples[count].s;
  const distances = samples.slice(0, count).map((sample, index) => samples[index + 1].s - sample.s);
  const reserve = gripMu === undefined ? 1 : plannerReserveFraction ?? 0.4;
  const localGripScale = cornerGripScale(cornerMemory, length);
  const gripLimitAtSpeed = (speed: number, distanceM: number) => {
    const localReserve = reserve * localGripScale(distanceM);
    if (gripMu === undefined || !gripConfig) return LATERAL_ACCELERATION_MPS2;
    if ((gripConfig.loadSensitivityExponent ?? 0) === 0) {
      const downforceAccel = downforce && dynamicVehicle
        ? 0.5 * downforce.airDensityKgM3 * downforce.coefficientAreaM2 * speed ** 2 / dynamicVehicle.massKg
        : 0;
      return localReserve * gripMu * (gripConfig.gravityMps2 + downforceAccel);
    }
    const totalDownforceN = downforce
      ? 0.5 * downforce.airDensityKgM3 * downforce.coefficientAreaM2 * speed ** 2
      : 0;
    const frontLoadPerWheel = dynamicVehicle
      ? (dynamicVehicle.massKg * gripConfig.gravityMps2 * gripConfig.frontStaticLoadFraction
        + totalDownforceN * (downforce?.frontBalance ?? gripConfig.frontStaticLoadFraction)) / 2
      : 0;
    const rearLoadPerWheel = dynamicVehicle
      ? (dynamicVehicle.massKg * gripConfig.gravityMps2 * (1 - gripConfig.frontStaticLoadFraction)
        + totalDownforceN * (1 - (downforce?.frontBalance ?? gripConfig.frontStaticLoadFraction))) / 2
      : 0;
    const totalCapacityN = 2 * wheelGripCapacityN(frontLoadPerWheel, gripConfig, gripMu)
      + 2 * wheelGripCapacityN(rearLoadPerWheel, gripConfig, gripMu);
    return localReserve * totalCapacityN / (dynamicVehicle?.massKg ?? gripConfig.referenceMassKg ?? 1);
  };
  const speeds = samples.slice(0, count).map((sample) => {
    let curveLimit = speedCap;
    const curve = Math.abs(sample.curvature);
    const localReserve = reserve * localGripScale(sample.s);
    if (curve > 0 && gripMu !== undefined && gripConfig) {
      if ((gripConfig.loadSensitivityExponent ?? 0) > 0) {
        let low = 0;
        let high = speedCap;
        for (let iteration = 0; iteration < 48; iteration += 1) {
          const mid = (low + high) / 2;
          if (mid * mid * curve <= gripLimitAtSpeed(mid, sample.s)) low = mid;
          else high = mid;
        }
        curveLimit = low;
      } else {
        const downforceGain = downforce && dynamicVehicle
          ? 0.5 * downforce.airDensityKgM3 * downforce.coefficientAreaM2 / dynamicVehicle.massKg
          : 0;
        const denominator = curve - localReserve * gripMu * downforceGain;
        if (denominator > 0) curveLimit = Math.sqrt(localReserve * gripMu * gripConfig.gravityMps2 / denominator);
      }
    } else if (curve > 0) {
      curveLimit = Math.sqrt(LATERAL_ACCELERATION_MPS2 / curve);
    }
    return Math.min(speedCap, curveLimit);
  });

  for (let iteration = 0; iteration < 1000; iteration += 1) {
    let changed = false;
    for (let index = 0; index < count; index += 1) {
      const next = (index + 1) % count;
      const lateralDemand = speeds[index] ** 2 * Math.abs(samples[index].curvature);
      const circleLongitudinal = gripMu === undefined || !gripConfig
        ? fixture.vehicle.maxAccelerationMps2
        : Math.sqrt(Math.max(0, gripLimitAtSpeed(speeds[index], samples[index].s) ** 2 - lateralDemand ** 2));
      let accelLimit = Math.min(dynamicVehicle?.maxAccelerationMps2 ?? fixture.vehicle.maxAccelerationMps2, circleLongitudinal);
      if (gripMu !== undefined && gripConfig) {
        accelLimit = Math.max(0, accelLimit - roadLoadAcceleration(speeds[index], roadLoad, dynamicVehicle?.massKg));
      }
      const candidate = Math.sqrt(speeds[index] ** 2 + 2 * accelLimit * distances[index]);
      if (candidate < speeds[next] - 1e-12) {
        speeds[next] = candidate;
        changed = true;
      }
    }
    for (let index = count - 1; index >= 0; index -= 1) {
      const next = (index + 1) % count;
      const lateralDemand = speeds[next] ** 2 * Math.abs(samples[next].curvature);
      const circleLongitudinal = gripMu === undefined || !gripConfig
        ? (dynamicVehicle?.maxBrakingMps2 ?? fixture.vehicle.maxBrakingMps2)
        : Math.sqrt(Math.max(0, gripLimitAtSpeed(speeds[next], samples[next].s) ** 2 - lateralDemand ** 2));
      let brakeLimit = Math.min(dynamicVehicle?.maxBrakingMps2 ?? fixture.vehicle.maxBrakingMps2, circleLongitudinal);
      if (gripMu !== undefined && gripConfig) {
        brakeLimit += roadLoadAcceleration(speeds[next], roadLoad, dynamicVehicle?.massKg);
      }
      const candidate = Math.sqrt(speeds[next] ** 2 + 2 * brakeLimit * distances[index]);
      if (candidate < speeds[index] - 1e-12) {
        speeds[index] = candidate;
        changed = true;
      }
    }
    if (!changed) return [...speeds, speeds[0]];
  }
  throw new Error("Speed profile did not converge");
}

function project(point: Point, points: Point[], arcLengths: number[], near?: number): ProjectedPoint {
  let bestDistance = Number.POSITIVE_INFINITY;
  let bestX = 0;
  let bestY = 0;
  let bestS = 0;
  let bestSegment = 0;
  // On mapped circuits stay on the same deck at crossings and close hairpins.
  // Eight adjacent samples in either direction span several simulation steps.
  const span = near === undefined ? points.length : 17;
  for (let k = 0; k < span; k++) {
    const index = near === undefined ? k : positiveModulo(near + k - 8, points.length);
    const start = points[index];
    const end = points[(index + 1) % points.length];
    const dx = end[0] - start[0];
    const dy = end[1] - start[1];
    const lengthSquared = dx * dx + dy * dy;
    if (lengthSquared <= 1e-24) continue;
    const fraction = Math.max(0, Math.min(1, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / lengthSquared));
    const x = start[0] + fraction * dx;
    const y = start[1] + fraction * dy;
    const distance = (point[0] - x) ** 2 + (point[1] - y) ** 2;
    if (distance < bestDistance) {
      bestDistance = distance;
      bestX = x;
      bestY = y;
      bestS = arcLengths[index] + fraction * Math.sqrt(lengthSquared);
      bestSegment = index;
    }
  }
  return { s: bestS, x: bestX, y: bestY, segment: bestSegment };
}

// New mapped layouts are constant-width strips. Check the actual driven
// branch at sub-metre intervals, including both endpoints of the movement.
function onMappedStrip(start: Point, end: Point, points: Point[], arc: number[], near: number, halfWidth: number) {
  const dx = end[0] - start[0], dy = end[1] - start[1];
  const n = Math.max(1, Math.ceil(Math.hypot(dx, dy) / 0.5));
  for (let i = 0; i <= n; i++) {
    const point: Point = [start[0] + dx * i / n, start[1] + dy * i / n];
    const projected = project(point, points, arc, near);
    if (Math.hypot(projected.x - point[0], projected.y - point[1]) > halfWidth) return false;
  }
  return true;
}

function pointAtArcLength(s: number, points: Point[], arcLengths: number[], trackLength: number): Point {
  const target = positiveModulo(s, trackLength);
  let low = 0;
  let high = arcLengths.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (arcLengths[middle] <= target) low = middle;
    else high = middle;
  }
  const start = points[low % points.length];
  const end = points[(low + 1) % points.length];
  const span = arcLengths[low + 1] - arcLengths[low];
  const fraction = span > 0 ? (target - arcLengths[low]) / span : 0;
  return [start[0] + fraction * (end[0] - start[0]), start[1] + fraction * (end[1] - start[1])];
}

function pointInRing(point: Point, ring: Point[]): { inside: boolean; edge: boolean } {
  let inside = false;
  for (let index = 0, previous = ring.length - 1; index < ring.length; previous = index, index += 1) {
    const [x1, y1] = ring[previous];
    const [x2, y2] = ring[index];
    const cross = (point[0] - x1) * (y2 - y1) - (point[1] - y1) * (x2 - x1);
    const dot = (point[0] - x1) * (point[0] - x2) + (point[1] - y1) * (point[1] - y2);
    if (Math.abs(cross) <= GEOMETRY_EPSILON && dot <= GEOMETRY_EPSILON) return { inside: false, edge: true };
    if ((y1 > point[1]) !== (y2 > point[1]) && point[0] < ((x2 - x1) * (point[1] - y1)) / (y2 - y1) + x1) inside = !inside;
  }
  return { inside, edge: false };
}

function inCorridor(point: Point, outer: Point[], inner: Point[]): boolean {
  const outside = pointInRing(point, outer);
  const hole = pointInRing(point, inner);
  return (outside.inside || outside.edge) && (!hole.inside || hole.edge);
}

export type CornerWindow = { cornerId: string; cornerName: string; centerM: number; halfWidthM: number; peakCurvature: number };

function nearestBoundaryDistance(point: Point, ring: Point[]): number {
  let minimumSquared = Infinity;
  for (let index = 0; index < ring.length; index += 1) {
    const [ax, ay] = ring[index];
    const [bx, by] = ring[(index + 1) % ring.length];
    const dx = bx - ax;
    const dy = by - ay;
    const denominator = dx * dx + dy * dy;
    const fraction = denominator > 0
      ? Math.max(0, Math.min(1, ((point[0] - ax) * dx + (point[1] - ay) * dy) / denominator))
      : 0;
    const x = ax + fraction * dx - point[0];
    const y = ay + fraction * dy - point[1];
    minimumSquared = Math.min(minimumSquared, x * x + y * y);
  }
  return Math.sqrt(minimumSquared);
}

export function deriveCornerWindows(samples: SandboxFixture["baselinePath"]["samples"], trackLength: number): CornerWindow[] {
  const peaks: { index: number; curvature: number }[] = [];
  for (let index = 0; index < samples.length; index += 1) {
    const previous = samples[(index - 1 + samples.length) % samples.length];
    const current = samples[index];
    const next = samples[(index + 1) % samples.length];
    const curvature = Math.abs(current.curvature);
    if (curvature < 0.0015 || curvature < Math.abs(previous.curvature) || curvature < Math.abs(next.curvature)) continue;
    peaks.push({ index, curvature });
  }
  const selected: typeof peaks = [];
  for (const peak of peaks.sort((a, b) => b.curvature - a.curvature)) {
    if (selected.some((existing) => {
      const distance = Math.abs(samples[existing.index].s - samples[peak.index].s);
      return Math.min(distance, trackLength - distance) < 55;
    })) continue;
    selected.push(peak);
  }
  return selected.map(({ index, curvature }) => {
    const centerM = samples[index].s;
    return {
      cornerId: `turn-${Math.round(centerM / 10) * 10}`,
      cornerName: `Turn at ${(centerM / 1000).toFixed(2)} km`,
      centerM,
      halfWidthM: 45,
      peakCurvature: curvature,
    };
  }).sort((a, b) => a.centerM - b.centerM);
}

function nearestCorner(
  sample: SandboxFixture["baselinePath"]["samples"][number],
  windows: CornerWindow[],
  trackLength: number,
): CornerWindow {
  const distance = ({ centerM }: CornerWindow) => {
    const difference = Math.abs(centerM - sample.s);
    return Math.min(difference, trackLength - difference);
  };
  const nearest = windows.reduce<CornerWindow | undefined>((best, candidate) =>
    !best || distance(candidate) < distance(best) ? candidate : best, undefined);
  if (nearest && distance(nearest) <= nearest.halfWidthM * 2) return nearest;
  const centerM = Math.round(sample.s / 10) * 10;
  return { cornerId: `section-${centerM}`, cornerName: `Section at ${(centerM / 1000).toFixed(2)} km`, centerM, halfWidthM: 45, peakCurvature: Math.abs(sample.curvature) };
}

function offTrackIncident(
  fixture: SandboxFixture,
  frame: ReplayFrame,
  samples: SandboxFixture["baselinePath"]["samples"],
  trackLength: number,
  targetSpeedMps: number,
  steeringPct: number,
): SandboxRun["incident"] {
  const sample = samples.reduce((best, candidate) => (
    Math.abs(candidate.s - frame[7]) < Math.abs(best.s - frame[7]) ? candidate : best
  ));
  const corner = nearestCorner(sample, deriveCornerWindows(samples, trackLength), trackLength);
  const edgeM = Math.min(
    nearestBoundaryDistance([frame[1], frame[2]], fixture.track.outer),
    nearestBoundaryDistance([frame[1], frame[2]], fixture.track.inner),
  );
  return {
    distanceM: round(frame[7], 1),
    cornerId: corner.cornerId,
    cornerName: corner.cornerName,
    speedKmh: round(frame[4] * 3.6, 1),
    targetSpeedKmh: round(targetSpeedMps * 3.6, 1),
    brakePct: round(frame[6] * 100, 1),
    steeringPct: round(steeringPct, 1),
    tyreUsePct: round((frame[8] ?? 0) * 100, 1),
    edgeM: round(edgeM, 1),
  };
}

function segmentRingParameters(start: Point, end: Point, ring: Point[], parameters: number[]): void {
  const rx = end[0] - start[0];
  const ry = end[1] - start[1];
  const lengthSquared = rx * rx + ry * ry;
  for (let index = 0; index < ring.length; index += 1) {
    const a = ring[index];
    const b = ring[(index + 1) % ring.length];
    if (Math.max(start[0], end[0]) < Math.min(a[0], b[0]) - GEOMETRY_EPSILON
      || Math.min(start[0], end[0]) > Math.max(a[0], b[0]) + GEOMETRY_EPSILON
      || Math.max(start[1], end[1]) < Math.min(a[1], b[1]) - GEOMETRY_EPSILON
      || Math.min(start[1], end[1]) > Math.max(a[1], b[1]) + GEOMETRY_EPSILON) continue;

    const sx = b[0] - a[0];
    const sy = b[1] - a[1];
    const qx = a[0] - start[0];
    const qy = a[1] - start[1];
    const denominator = rx * sy - ry * sx;
    if (Math.abs(denominator) > GEOMETRY_EPSILON) {
      const t = (qx * sy - qy * sx) / denominator;
      const u = (qx * ry - qy * rx) / denominator;
      if (t >= -GEOMETRY_EPSILON && t <= 1 + GEOMETRY_EPSILON && u >= -GEOMETRY_EPSILON && u <= 1 + GEOMETRY_EPSILON) {
        parameters.push(Math.max(0, Math.min(1, t)));
      }
    } else if (Math.abs(qx * ry - qy * rx) <= GEOMETRY_EPSILON && lengthSquared > 0) {
      const t1 = (qx * rx + qy * ry) / lengthSquared;
      const t2 = t1 + (sx * rx + sy * ry) / lengthSquared;
      if (t1 >= 0 && t1 <= 1) parameters.push(t1);
      if (t2 >= 0 && t2 <= 1) parameters.push(t2);
    }
  }
}

function corridorCoversSegment(start: Point, end: Point, outer: Point[], inner: Point[]): boolean {
  const parameters = [0, 1];
  segmentRingParameters(start, end, outer, parameters);
  segmentRingParameters(start, end, inner, parameters);
  parameters.sort((a, b) => a - b);
  let previous = -1;
  for (const parameter of parameters) {
    if (parameter - previous > GEOMETRY_EPSILON && previous >= 0) {
      const middle = (previous + parameter) / 2;
      if (!inCorridor([start[0] + (end[0] - start[0]) * middle, start[1] + (end[1] - start[1]) * middle], outer, inner)) return false;
    }
    previous = parameter;
  }
  return inCorridor(start, outer, inner) && inCorridor(end, outer, inner);
}

interface RacingPath {
  points: Point[];
  cumulative: number[];
  samples: SandboxFixture["baselinePath"]["samples"];
}

function smoothStep(value: number): number {
  const t = Math.max(0, Math.min(1, value));
  return t * t * (3 - 2 * t);
}

function buildRacingLine(fixture: SandboxFixture, strategy: LineStrategy): RacingPath | undefined {
  const source = fixture.baselinePath.samples;
  const count = source.length - 1;
  if (count < 4 || (strategy !== "wide-entry" && strategy !== "late-apex")) return undefined;
  const trackLength = source[count].s;
  if (!(trackLength > 0)) return undefined;
  const offsets = Array<number>(count).fill(0);
  const windows = deriveCornerWindows(source.slice(0, count), trackLength);
  for (const corner of windows) {
    const cornerSample = source.slice(0, count).reduce((best, sample) =>
      Math.abs(sample.s - corner.centerM) < Math.abs(best.s - corner.centerM) ? sample : best, source[0]);
    const turnSign = Math.sign(cornerSample.curvature);
    if (!turnSign) continue;
    const half = Math.min(corner.halfWidthM, 0.18 * trackLength);
    const apexS = corner.centerM + (strategy === "late-apex" ? Math.min(9, half * 0.25) : 0);
    for (let index = 0; index < count; index += 1) {
      let delta = source[index].s - apexS;
      delta = ((delta + trackLength / 2) % trackLength + trackLength) % trackLength - trackLength / 2;
      const normalized = delta / half;
      const distance = Math.abs(normalized);
      if (distance > 1.35) continue;
      const outside = strategy === "wide-entry" ? 4.2 : 3.2;
      const inside = strategy === "wide-entry" ? 4.2 : 4.5;
      const edgeValue = -outside;
      let profile: number;
      if (normalized <= 0) {
        const fraction = smoothStep((normalized + 1) / 1);
        profile = edgeValue + (inside - edgeValue) * fraction;
      } else {
        const fraction = smoothStep(normalized);
        profile = inside + (edgeValue - inside) * fraction;
      }
      if (distance > 1) profile *= 1 - smoothStep((distance - 1) / 0.35);
      // Overlapping corner windows choose the strongest requested displacement.
      const offset = turnSign * profile;
      if (Math.abs(offset) > Math.abs(offsets[index])) offsets[index] = offset;
    }
  }

  const points: Point[] = [];
  for (let index = 0; index < count; index += 1) {
    const previous = source[(index - 1 + count) % count];
    const next = source[(index + 1) % count];
    const dx = next.x - previous.x;
    const dy = next.y - previous.y;
    const tangentLength = Math.hypot(dx, dy);
    if (tangentLength < 1e-6) return undefined;
    const normalX = -dy / tangentLength;
    const normalY = dx / tangentLength;
    let offset = offsets[index];
    const base: Point = [source[index].x, source[index].y];
    const isSafe = (distance: number) => {
      if (fixture.track.halfWidthM) return Math.abs(distance) <= fixture.track.halfWidthM - 1.2;
      const point: Point = [base[0] + normalX * distance, base[1] + normalY * distance];
      return inCorridor(point, fixture.track.outer, fixture.track.inner)
        && nearestBoundaryDistance(point, fixture.track.outer) >= 1.2
        && nearestBoundaryDistance(point, fixture.track.inner) >= 1.2;
    };
    if (!isSafe(offset)) {
      // Reduce each requested move against the actual polygon corridor. If even
      // the reference line fails this check, reject the candidate entirely.
      if (!isSafe(0)) return undefined;
      let safe = 0;
      let unsafe = offset;
      for (let iteration = 0; iteration < 16; iteration += 1) {
        const middle = (safe + unsafe) / 2;
        if (isSafe(middle)) safe = middle;
        else unsafe = middle;
      }
      offset = safe;
    }
    points.push([base[0] + normalX * offset, base[1] + normalY * offset]);
  }

  // Reject sharp kinks or paths whose connecting segments leave the usable track.
  for (let index = 0; index < count; index += 1) {
    const a = points[index];
    const b = points[(index + 1) % count];
    if (fixture.track.halfWidthM) {
      // Each endpoint stays within the corresponding centreline segment's
      // radius. Its capsule is convex, so the joining segment is covered too.
      continue;
    }
    if (!corridorCoversSegment(a, b, fixture.track.outer, fixture.track.inner)) return undefined;
  }
  const cumulative = [0];
  for (let index = 0; index < count; index += 1) {
    const a = points[index];
    const b = points[(index + 1) % count];
    cumulative.push(cumulative[index] + Math.hypot(b[0] - a[0], b[1] - a[1]));
  }
  const length = cumulative[count];
  const curvatureStencil = Math.max(1, Math.floor(count / 64));
  const samples = points.map((point, index) => {
    // Match Python's centerline curvature stencil (about 1/64 of the lap).
    // A local vertex stencil magnifies polygon-offset noise into false speed limits.
    const before = points[(index - curvatureStencil + count) % count];
    const after = points[(index + curvatureStencil) % count];
    const a = Math.hypot(point[0] - before[0], point[1] - before[1]);
    const b = Math.hypot(after[0] - point[0], after[1] - point[1]);
    const c = Math.hypot(after[0] - before[0], after[1] - before[1]);
    const cross = (point[0] - before[0]) * (after[1] - before[1]) - (point[1] - before[1]) * (after[0] - before[0]);
    const curvature = a * b * c > 1e-9 ? 2 * cross / (a * b * c) : 0;
    return { x: point[0], y: point[1], s: cumulative[index], curvature };
  });
  samples.push({ ...samples[0], s: length });
  return { points, cumulative, samples };
}

function gateSide(point: Point, origin: Point, normal: Point): number {
  const distance = normal[0] * (point[0] - origin[0]) + normal[1] * (point[1] - origin[1]);
  return Math.abs(distance) > 1e-9 ? distance : 0;
}

function pointOnGate(point: Point, gate: [Point, Point], tangent: Point, length: number): boolean {
  const along = tangent[0] * (point[0] - gate[0][0]) + tangent[1] * (point[1] - gate[0][1]);
  return along >= -1e-9 && along <= length + 1e-9;
}

async function simulateRun(
  fixture: SandboxFixture,
  speedCap: number,
  setupId: string,
  gripMu: number | undefined,
  downforceAreaM2: number | undefined,
  fourWheel: boolean,
  gearSetupId: GearSetupId | undefined,
  carId: string | undefined,
  ballastKg: number | undefined,
  index: 0 | 1,
  onProgress: (progress: SimulationProgress) => void,
  driverTuning?: DriverTuning,
  cornerMemory: CornerMemory = [],
  lineStrategy: LineStrategy = "centreline",
): Promise<SandboxRun> {
  const carPreset = carId === undefined ? undefined : fixture.vehiclePresets?.[carId];
  const maximumSpeedCap = carPreset?.dynamicVehicle.maxSpeedMps ?? 32;
  if (!(Number.isFinite(speedCap) && speedCap >= 12 && speedCap <= maximumSpeedCap)) {
    throw new Error(`Speed caps must be from 12 to ${maximumSpeedCap} m/s`);
  }
  const points = fixture.centerline.points;
  const cumulative = [0];
  for (let i = 0; i < points.length; i += 1) {
    const next = points[(i + 1) % points.length];
    cumulative.push(cumulative[i] + Math.hypot(next[0] - points[i][0], next[1] - points[i][1]));
  }
  const trackLength = cumulative[cumulative.length - 1];
  const pathSamples = fixture.baselinePath.samples;
  const racingPath = lineStrategy === "centreline" ? undefined : buildRacingLine(fixture, lineStrategy);
  const effectiveLineStrategy: LineStrategy = racingPath ? lineStrategy : "centreline";
  // A geometrically valid candidate is used for steering and curvature planning;
  // progress, finish crossings, and incident distances remain on the track reference.
  const controlPoints = racingPath?.points ?? points;
  const controlCumulative = racingPath?.cumulative ?? cumulative;
  const controlLength = controlCumulative[controlCumulative.length - 1];
  const controlSamples = racingPath?.samples ?? pathSamples;
  const controlFixture = racingPath
    ? { ...fixture, baselinePath: { samples: controlSamples } }
    : fixture;
  const curvature = [...fixture.centerline.curvature, fixture.centerline.curvature[0]];
  const pathS = controlSamples.map((sample) => sample.s);
  if (carId !== undefined && (!carPreset || carPreset.schemaVersion !== 1 || carPreset.carId !== carId)) {
    throw new Error(`Unknown vehicle preset: ${carId}`);
  }
  const baseDynamicVehicle = carPreset?.dynamicVehicle ?? fixture.dynamicVehicle;
  const effectiveBallastKg = carPreset ? ballastKg ?? 0 : undefined;
  const selectedDynamicVehicle = baseDynamicVehicle && carPreset
    ? {
      ...baseDynamicVehicle,
      massKg: baseDynamicVehicle.massKg + (effectiveBallastKg ?? 0),
    }
    : baseDynamicVehicle;
  const dynamicVehicle = gripMu === undefined || !selectedDynamicVehicle
    ? undefined
    : { ...selectedDynamicVehicle, maxSpeedMps: speedCap };
  const selectedGripConfig = carPreset?.gripConfig ?? fixture.gripConfig;
  const gripConfig = gripMu === undefined || !selectedGripConfig
    ? undefined
    : { ...selectedGripConfig, mu: gripMu };
  const selectedDownforceConfig = carPreset?.downforceConfig ?? fixture.downforceConfig;
  const downforce = downforceAreaM2 === undefined || !selectedDownforceConfig
    ? undefined
    : { ...selectedDownforceConfig, coefficientAreaM2: downforceAreaM2 };
  const roadLoad = carPreset
    ? roadLoadForVehiclePreset(fixture, carPreset, setupId)
    : roadLoadForSetup(fixture, setupId);
  const powertrain = gearSetupId === undefined ? undefined : carPreset?.powertrainConfig ?? fixture.powertrainConfig;
  const baseDoubleTrack = carPreset?.doubleTrackConfig ?? fixture.doubleTrackConfig;
  const doubleTrack = fourWheel && baseDoubleTrack
    ? { ...baseDoubleTrack, driveForceRearFraction: powertrain?.driveForceRearFraction ?? carPreset?.driveForceRearFraction ?? baseDoubleTrack.driveForceRearFraction }
    : undefined;
  const controlCornerMemory = racingPath ? cornerMemory.map((margin) => {
    let nearestIndex = 0;
    let nearestDistance = Infinity;
    for (let index = 0; index < pathSamples.length - 1; index += 1) {
      const difference = Math.abs(pathSamples[index].s - margin.centerM);
      const distance = Math.min(difference, trackLength - difference);
      if (distance < nearestDistance) { nearestDistance = distance; nearestIndex = index; }
    }
    return { ...margin, centerM: controlSamples[nearestIndex].s };
  }) : cornerMemory;
  const adaptive = Boolean(carPreset && doubleTrack && fixture.planner !== "legacy");
  const reserveFraction = driverTuning?.gripUse ?? carPreset?.gripPlannerReserveFraction ?? fixture.gripPlannerReserveFraction ?? 0.4;
  let pathSpeed: number[];
  if (adaptive && dynamicVehicle && gripConfig && doubleTrack && gripMu !== undefined) {
    const bends = adaptivePathCurvature(controlSamples);
    pathSpeed = buildWheelSpeedProfile({
      samples: controlSamples.map((sample, i) => ({ ...sample, curvature: bends[i] })),
      speedCapMps: speedCap, vehicle: dynamicVehicle, grip: gripConfig, mu: gripMu,
      doubleTrack, downforce, reserveFraction,
      localSpeedScale: cornerGripScale(controlCornerMemory, pathS[pathS.length - 1]),
      roadLoadAcceleration: speed => roadLoadAcceleration(speed, roadLoad, dynamicVehicle.massKg),
      availableAcceleration: powertrain && gearSetupId ? speed => {
        // Predict the gear reached while accelerating through the shift points.
        let gear = 1;
        for (;;) {
          const next = advancePowertrain({ gear }, speed, 0, dynamicVehicle, powertrain, gearSetupId);
          if (next.state.gear <= gear) return next.sample.availableAccelerationMps2;
          gear = next.state.gear;
        }
      } : undefined,
    });
  } else {
    pathSpeed = buildSpeedProfile(controlFixture, speedCap, gripMu, roadLoad, downforce, dynamicVehicle ?? selectedDynamicVehicle, gripConfig ?? selectedGripConfig, reserveFraction, controlCornerMemory);
  }
  const vehicle = fixture.vehicle;
  if (gripMu !== undefined && (!dynamicVehicle || !gripConfig || !(gripMu > 0))) {
    throw new Error("Grip simulation requires dynamicVehicle and gripConfig fixture data, plus a positive μ");
  }
  if (downforceAreaM2 !== undefined && (!Number.isFinite(downforceAreaM2) || downforceAreaM2 < 0 || !downforce || !gripMu || !dynamicVehicle || !gripConfig)) {
    throw new Error("Downforce simulation requires a non-negative area and valid dynamic-grip fixture config");
  }
  if (fourWheel && (!gripMu || !dynamicVehicle || !gripConfig || !doubleTrack || doubleTrack.schemaVersion !== 1)) {
    throw new Error("Four-wheel simulation requires a valid dynamic grip and doubleTrackConfig");
  }
  const gate = fixture.track.gate.line;
  const gateDx = gate[1][0] - gate[0][0];
  const gateDy = gate[1][1] - gate[0][1];
  const gateLength = Math.hypot(gateDx, gateDy);
  const tangent: Point = [gateDx / gateLength, gateDy / gateLength];
  const forward = fixture.track.gate.forward;
  const orientation = -tangent[1] * forward[0] + tangent[0] * forward[1] > 0 ? 1 : -1;
  const normal: Point = [-tangent[1] * orientation, tangent[0] * orientation];
  const start = fixture.initialState;
  const startSpeed = Math.min(speedCap, Math.max(start.speed, carPreset?.rollingStartSpeedMps ?? start.speed));
  let state: State = { ...start, speed: startSpeed, ...(dynamicVehicle ? { vx: startSpeed, vy: 0, yawRate: 0 } : {}) };
  let projection = project([state.x, state.y], points, cumulative);
  let controlProjection = racingPath ? project([state.x, state.y], controlPoints, controlCumulative) : projection;
  const initialSide = gateSide([state.x, state.y], gate[0], normal);
  let lapStart = initialSide === 0 && pointOnGate([state.x, state.y], gate, tangent, gateLength) ? 0 : null;
  let winding = 0;
  let progress = 0;
  let steps = 0;
  let lastTargetSpeedMps = startSpeed;
  let lastSteeringPct = 0;
  let outcome: SandboxRun["outcome"] = "time_limit";
  let lapTime: number | null = null;
  let powertrainState: PowertrainState = { gear: 1 };
  const initialLoads = (downforce || doubleTrack) && dynamicVehicle && gripConfig && gripMu !== undefined
    ? axleNormalLoads(
      { x: state.x, y: state.y, heading: state.heading, vx: state.vx ?? state.speed, vy: state.vy ?? 0, yawRate: state.yawRate ?? 0 },
      { steering: 0, acceleration: 0 }, dynamicVehicle, gripConfig, gripMu, downforce, doubleTrack,
    )
    : undefined;
  const initialDynamic: DynamicState = { x: state.x, y: state.y, heading: state.heading, vx: state.vx ?? state.speed, vy: state.vy ?? 0, yawRate: state.yawRate ?? 0 };
  const initialWheelLoads = doubleTrack && dynamicVehicle && gripConfig && gripMu !== undefined
    ? wheelNormalLoads(initialDynamic, { steering: 0, acceleration: 0 }, dynamicVehicle, gripConfig, gripMu, doubleTrack, downforce)
    : undefined;
  const initialWheelUtil = doubleTrack && dynamicVehicle && gripConfig && gripMu !== undefined
    ? wheelUtilization(initialDynamic, { steering: 0, acceleration: 0 }, dynamicVehicle, gripConfig, gripMu, doubleTrack, downforce)
    : undefined;
  const initialGear = powertrain && gearSetupId && dynamicVehicle
    ? advancePowertrain(powertrainState, state.vx ?? state.speed, 0, dynamicVehicle, powertrain, gearSetupId)
    : undefined;
  const frames: ReplayFrame[] = [replayFrame(0, round(state.x, 3), round(state.y, 3), round(state.heading, 5), round(state.speed, 3), 0, 0, 0, gripMu === undefined ? undefined : 0, initialLoads, initialWheelLoads, initialWheelUtil, initialGear?.sample.gear, initialGear?.sample.engineRpm)];

  while (steps < fixture.maxSteps) {
    const arcLength = positiveModulo(
      racingPath ? controlProjection.s : (gripMu === undefined ? progress : projection.s),
      controlSamples[controlSamples.length - 1].s,
    );
    let targetSpeed = interpolate(arcLength, pathS, pathSpeed);
    let plannedAcceleration = 0;
    if (gripMu !== undefined) {
      const speedLookaheadM = driverTuning?.brakingPreviewM ?? carPreset?.speedPlannerLookaheadM ?? 20;
      const speedAt = (ahead: number) => interpolate(positiveModulo(arcLength + ahead, pathS[pathS.length - 1]), pathS, pathSpeed);
      if (adaptive) {
        // Track the energy change over the upcoming control step. The backward
        // pass already includes stopping distance. Preview adds a speed-dependent
        // lead for braking only, so it cannot trigger throttle before the apex.
        const vx = state.vx ?? state.speed;
        const step = Math.max(1, vx * fixture.dtS);
        // A quarter of the preview at vehicle maximum, reducing with speed.
        // A user-selected speed limiter must not change the driver's response.
        const lead = 0.25 * speedLookaheadM * vx / maximumSpeedCap;
        const ahead = speedAt(step);
        plannedAcceleration = (ahead ** 2 - targetSpeed ** 2) / (2 * step);
        targetSpeed = Math.min(targetSpeed, speedAt(lead));
      } else {
        targetSpeed = Math.min(targetSpeed, speedAt(speedLookaheadM));
      }
    }
    const [offset, headingError, upcomingCurvature] = gripMu === undefined
      ? observationFeatures(fixture, state, projection, cumulative, trackLength, curvature)
      : [0, 0, 0];
    const dynamicState: DynamicState | undefined = dynamicVehicle ? {
      x: state.x, y: state.y, heading: state.heading,
      vx: state.vx ?? state.speed, vy: state.vy ?? 0, yawRate: state.yawRate ?? 0,
    } : undefined;
    const gripEnabled = dynamicVehicle !== undefined && gripConfig !== undefined && gripMu !== undefined && dynamicState !== undefined;
    let steeringAction: number;
    let longitudinalAction: number;
    let steering: number;
    let commandedAcceleration: number;
    if (gripEnabled) {
      // Both planners use the same pure-pursuit steering and pedal normalization.
      const lookahead = Math.max(6, (driverTuning?.steeringPreviewS ?? carPreset?.steeringLookaheadTimeS ?? 1.4) * dynamicState.vx);
      const target = pointAtArcLength(controlProjection.s + lookahead, controlPoints, controlCumulative, controlLength);
      const dx = target[0] - dynamicState.x;
      const dy = target[1] - dynamicState.y;
      const distanceSquared = Math.max(dx * dx + dy * dy, 1e-12);
      const wheelbase = wheelbaseM(dynamicVehicle);
      const curvatureCommand = 2 * (-dx * Math.sin(dynamicState.heading) + dy * Math.cos(dynamicState.heading)) / distanceSquared;
      const understeer = dynamicVehicle.massKg
        * (dynamicVehicle.rearAxleDistanceM / dynamicVehicle.frontCorneringStiffnessNPerRad
          - dynamicVehicle.frontAxleDistanceM / dynamicVehicle.rearCorneringStiffnessNPerRad)
        / wheelbase;
      steering = Math.max(-dynamicVehicle.maxSteeringAngleRad, Math.min(
        dynamicVehicle.maxSteeringAngleRad,
        Math.atan(wheelbase * curvatureCommand) + understeer * curvatureCommand * dynamicState.vx ** 2,
      ));
      steeringAction = steering / dynamicVehicle.maxSteeringAngleRad;
      const acceleration = plannedAcceleration + SPEED_GAIN_PER_S * (targetSpeed - dynamicState.vx)
        + roadLoadAcceleration(targetSpeed, roadLoad, dynamicVehicle.massKg);
      const accelLimit = acceleration >= 0
        ? dynamicVehicle.maxAccelerationMps2
        : dynamicVehicle.maxBrakingMps2;
      commandedAcceleration = Math.max(-dynamicVehicle.maxBrakingMps2, Math.min(dynamicVehicle.maxAccelerationMps2, acceleration));
      longitudinalAction = commandedAcceleration / accelLimit;
    } else {
      const stateSpeed = state.vx === undefined ? state.speed : Math.hypot(state.vx, state.vy ?? 0);
      const normalizedSpeed = Math.fround(stateSpeed / speedCap) * speedCap;
      const observedOffset = OBSERVATION_OFFSET_SCALE_M * Math.atanh(
        Math.max(-0.999999, Math.min(0.999999, Math.fround(Math.tanh(offset / OBSERVATION_OFFSET_SCALE_M)))),
      );
      const observedHeadingError = Math.atan2(
        Math.fround(Math.sin(headingError)),
        Math.fround(Math.cos(headingError)),
      );
      const observedCurvature = Math.atanh(
        Math.max(-0.999999, Math.min(0.999999, Math.fround(Math.tanh(OBSERVATION_CURVATURE_SCALE_M * upcomingCurvature)))),
      ) / OBSERVATION_CURVATURE_SCALE_M;
      const desiredSteering = Math.atan(vehicle.wheelbaseM * observedCurvature)
        - HEADING_GAIN * observedHeadingError
        - Math.atan2(LATERAL_GAIN_PER_S * observedOffset, Math.max(normalizedSpeed, 1));
      steeringAction = Math.fround(Math.max(-1, Math.min(1, desiredSteering / vehicle.maxSteeringAngleRad)));
      const acceleration = SPEED_GAIN_PER_S * (targetSpeed - normalizedSpeed)
        + roadLoadAcceleration(targetSpeed, roadLoad);
      const accelLimit = acceleration >= 0 ? vehicle.maxAccelerationMps2 : vehicle.maxBrakingMps2;
      longitudinalAction = Math.fround(Math.max(-1, Math.min(1, acceleration / accelLimit)));
      steering = steeringAction * vehicle.maxSteeringAngleRad;
      commandedAcceleration = longitudinalAction * accelLimit;
    }
    lastTargetSpeedMps = targetSpeed;
    lastSteeringPct = Math.abs(steeringAction) * 100;
    let powertrainSample: ReturnType<typeof advancePowertrain>["sample"] | undefined;
    if (powertrain && gearSetupId && dynamicVehicle && dynamicState) {
      const advanced = advancePowertrain(powertrainState, dynamicState.vx, commandedAcceleration, dynamicVehicle, powertrain, gearSetupId);
      powertrainState = advanced.state;
      powertrainSample = advanced.sample;
      commandedAcceleration = powertrainSample.deliveredAccelerationMps2;
      const pedalLimit = commandedAcceleration >= 0 ? dynamicVehicle.maxAccelerationMps2 : dynamicVehicle.maxBrakingMps2;
      longitudinalAction = commandedAcceleration >= 0
        ? powertrainSample.throttle
        : commandedAcceleration / pedalLimit;
    }
    const longitudinalLoad = roadLoadAcceleration(
      dynamicState ? dynamicState.vx : state.speed,
      roadLoad,
      dynamicVehicle?.massKg,
    );
    let next: State;
    let intervalUtilization = 0;
    let intervalLoads: { frontLoadN: number; rearLoadN: number; totalDownforceN: number } | undefined;
    let intervalWheelLoads: WheelValues | undefined;
    let intervalWheelUtil: WheelValues | undefined;
    if (gripEnabled) {
      const control = { steering, acceleration: commandedAcceleration };
      const util = axleUtilization(dynamicState, control, dynamicVehicle, gripConfig, gripMu, downforce, doubleTrack);
      intervalUtilization = Math.max(util.front, util.rear);
      if (downforce || doubleTrack) intervalLoads = axleNormalLoads(dynamicState, control, dynamicVehicle, gripConfig, gripMu, downforce, doubleTrack);
      if (doubleTrack) {
        intervalWheelLoads = wheelNormalLoads(dynamicState, control, dynamicVehicle, gripConfig, gripMu, doubleTrack, downforce);
        intervalWheelUtil = wheelUtilization(dynamicState, control, dynamicVehicle, gripConfig, gripMu, doubleTrack, downforce);
      }
      const blend = lowSpeedBlend(dynamicState.vx, dynamicVehicle);
      const dynamicNext = blend <= 0
        ? dynamicState
        : dynamicGripStep(dynamicState, control, dynamicVehicle, gripConfig, gripMu, fixture.dtS, (speed) => roadLoadAcceleration(speed, roadLoad, dynamicVehicle.massKg), downforce, doubleTrack);
      const kinematicAeroAccel = downforce
        ? 0.5 * downforce.airDensityKgM3 * downforce.coefficientAreaM2
          * Math.max(dynamicState.vx, 0) ** 2 / dynamicVehicle.massKg
        : 0;
      const kinematicAccelLimit = gripConfig && gripMu !== undefined
        ? gripMu * (gripConfig.gravityMps2 + kinematicAeroAccel)
        : Infinity;
      const kinematicCommand = Math.max(-kinematicAccelLimit, Math.min(kinematicAccelLimit, commandedAcceleration));
      const kinematicLoad = roadLoadAcceleration(dynamicState.vx, roadLoad, dynamicVehicle.massKg);
      const kinematicSpeed = Math.min(dynamicVehicle.maxSpeedMps, Math.max(0, dynamicState.vx + (kinematicCommand - kinematicLoad) * fixture.dtS));
      const kinematicHeading = wrapAngle(state.heading + (kinematicSpeed / wheelbaseM(dynamicVehicle)) * Math.tan(steering) * fixture.dtS);
      const kinematic: DynamicState = {
        x: state.x + kinematicSpeed * Math.cos(kinematicHeading) * fixture.dtS,
        y: state.y + kinematicSpeed * Math.sin(kinematicHeading) * fixture.dtS,
        heading: kinematicHeading,
        vx: kinematicSpeed,
        vy: 0,
        yawRate: (kinematicSpeed / wheelbaseM(dynamicVehicle)) * Math.tan(steering),
      };
      const stepped = blend <= 0 ? kinematic : blend >= 1 ? dynamicNext : blendState(kinematic, dynamicNext, blend);
      next = { x: stepped.x, y: stepped.y, heading: stepped.heading, speed: Math.hypot(stepped.vx, stepped.vy), vx: stepped.vx, vy: stepped.vy, yawRate: stepped.yawRate };
    } else {
      const speed = Math.min(speedCap, Math.max(0, state.speed + (commandedAcceleration - longitudinalLoad) * fixture.dtS));
      const heading = wrapAngle(state.heading + (speed / vehicle.wheelbaseM) * Math.tan(steering) * fixture.dtS);
      next = { x: state.x + speed * Math.cos(heading) * fixture.dtS, y: state.y + speed * Math.sin(heading) * fixture.dtS, heading, speed };
    }
    steps += 1;
    const movementStart: Point = [state.x, state.y];
    const movementEnd: Point = [next.x, next.y];
    const halfWidth = fixture.track.halfWidthM;
    const nextProjection = project(movementEnd, points, cumulative, halfWidth ? projection.segment : undefined);
    const nextControlProjection = racingPath ? project(movementEnd, controlPoints, controlCumulative, halfWidth ? controlProjection.segment : undefined) : nextProjection;

    const covered = halfWidth
      ? onMappedStrip(movementStart, movementEnd, points, cumulative, projection.segment, halfWidth)
      : corridorCoversSegment(movementStart, movementEnd, fixture.track.outer, fixture.track.inner);
    if (!covered) {
      outcome = "off_track";
      state = next;
      frames.push(replayFrame(round(steps * fixture.dtS, 1), round(state.x, 3), round(state.y, 3), round(state.heading, 5), round(state.speed, 3), round(Math.max(longitudinalAction, 0), 3), round(Math.max(-longitudinalAction, 0), 3), round(progress, 3), gripMu === undefined ? undefined : round(intervalUtilization, 6), intervalLoads, intervalWheelLoads, intervalWheelUtil, powertrainSample?.gear, powertrainSample?.engineRpm));
      break;
    }

    const half = trackLength / 2;
    const deltaProgress = positiveModulo(nextProjection.s - projection.s + half, trackLength) - half;
    progress += deltaProgress;
    const crossing = checkGate(movementStart, movementEnd, gate, tangent, normal, gateLength, steps, fixture.dtS, lapStart, winding);
    lapStart = crossing.lapStart;
    winding = crossing.winding;
    if (crossing.lapTime !== null) {
      outcome = "lap_complete";
      lapTime = crossing.lapTime;
    }
    state = next;
    projection = nextProjection;
    controlProjection = nextControlProjection;
    frames.push(replayFrame(round(steps * fixture.dtS, 1), round(state.x, 3), round(state.y, 3), round(state.heading, 5), round(state.speed, 3), round(Math.max(longitudinalAction, 0), 3), round(Math.max(-longitudinalAction, 0), 3), round(progress, 3), gripMu === undefined ? undefined : round(intervalUtilization, 6), intervalLoads, intervalWheelLoads, intervalWheelUtil, powertrainSample?.gear, powertrainSample?.engineRpm));
    if (outcome === "lap_complete") break;

    if (steps % PROGRESS_INTERVAL_STEPS === 0) {
      onProgress({ index, fraction: steps / fixture.maxSteps });
      await new Promise<void>((resume) => setTimeout(resume, 0));
    }
  }
  onProgress({ index, fraction: 1 });
  const incident = outcome === "off_track"
    ? offTrackIncident(fixture, frames.at(-1)!, pathSamples, trackLength, lastTargetSpeedMps, lastSteeringPct)
    : undefined;
  return {
    label: `${effectiveLineStrategy === "centreline" ? "Centreline baseline" : `Racing line (${effectiveLineStrategy})`} · ${speedCap} m/s · ${setupId}`,
    lineStrategy: effectiveLineStrategy,
    outcome,
    lapTime,
    speedCapMps: speedCap,
    setupId,
    ...(gripMu === undefined ? {} : { gripMu }),
    ...(downforceAreaM2 === undefined ? {} : { downforceAreaM2 }),
    ...(fourWheel ? { fourWheel: true } : {}),
    ...(gearSetupId === undefined ? {} : { gearSetupId }),
    ...(carPreset ? {
      carId: carPreset.carId,
      carName: carPreset.name,
      ballastKg: effectiveBallastKg,
      massKg: selectedDynamicVehicle?.massKg,
    } : {}),
    ...(incident ? { incident } : {}),
    frames,
  };
}

function roadLoadForSetup(fixture: SandboxFixture, setupId: string): RoadLoadConfig | undefined {
  const config = fixture.setups?.[setupId];
  if (!config) {
    if (!fixture.setups && setupId === "standard") return undefined;
    throw new Error(`Unknown road-load setup: ${setupId}`);
  }
  validateRoadLoadConfig(config, `road-load setup: ${setupId}`);
  return config;
}

function validateRoadLoadConfig(config: RoadLoadConfig, label: string): void {
  const values = [config.massKg, config.gravityMps2, config.airDensityKgM3, config.dragCoefficient, config.frontalAreaM2, config.rollingResistanceCoefficient];
  if (config.schemaVersion !== 1 || values.some((value) => !Number.isFinite(value))
    || !(config.massKg > 0) || !(config.gravityMps2 > 0) || !(config.airDensityKgM3 > 0)
    || !(config.dragCoefficient >= 0) || !(config.frontalAreaM2 > 0) || !(config.rollingResistanceCoefficient >= 0)) {
    throw new Error(`Invalid ${label}`);
  }
}

function roadLoadForVehiclePreset(fixture: SandboxFixture, preset: SandboxVehiclePreset, setupId: string): RoadLoadConfig {
  const config = preset.roadLoadConfig;
  validateRoadLoadConfig(config, `vehicle road-load config: ${preset.carId}`);
  if (setupId === "standard") return config;
  if (setupId === "low_drag") {
    const standard = fixture.setups?.standard;
    const lowDrag = fixture.setups?.low_drag;
    if (!standard || !lowDrag || standard.dragCoefficient <= 0) {
      throw new Error("Low-drag car runs require standard and low_drag reference setups");
    }
    validateRoadLoadConfig(standard, "standard reference road-load setup");
    validateRoadLoadConfig(lowDrag, "low_drag reference road-load setup");
    const adjusted = { ...config, dragCoefficient: config.dragCoefficient * lowDrag.dragCoefficient / standard.dragCoefficient };
    validateRoadLoadConfig(adjusted, `vehicle road-load setup: ${setupId}`);
    return adjusted;
  }
  throw new Error(`Unknown road-load setup: ${setupId}`);
}

function roadLoadAcceleration(speedMps: number, config: RoadLoadConfig | undefined, massKg = config?.massKg): number {
  if (!config || speedMps <= 0) return 0;
  const referenceMassKg = massKg ?? config.massKg;
  const aerodynamicForceN = 0.5 * config.airDensityKgM3 * config.dragCoefficient
    * config.frontalAreaM2 * speedMps ** 2;
  return aerodynamicForceN / referenceMassKg
    + config.rollingResistanceCoefficient * config.gravityMps2;
}

function observationFeatures(
  fixture: SandboxFixture,
  state: State,
  projection: ProjectedPoint,
  cumulative: number[],
  trackLength: number,
  curvature: number[],
): [number, number, number] {
  const index = projection.segment;
  const a = fixture.centerline.points[index];
  const b = fixture.centerline.points[(index + 1) % fixture.centerline.points.length];
  const tangent = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const offset = Math.cos(tangent) * (state.y - projection.y) - Math.sin(tangent) * (state.x - projection.x);
  const headingError = wrapAngle(state.heading - tangent);
  const ahead = positiveModulo(projection.s + 10, trackLength);
  const upcomingCurvature = interpolate(ahead, cumulative, curvature);
  return [offset, headingError, upcomingCurvature];
}

function checkGate(
  start: Point,
  end: Point,
  gate: [Point, Point],
  tangent: Point,
  normal: Point,
  gateLength: number,
  steps: number,
  dt: number,
  lapStart: number | null,
  winding: number,
): { lapStart: number | null; winding: number; lapTime: number | null } {
  const before = gateSide(start, gate[0], normal);
  const after = gateSide(end, gate[0], normal);
  if ((before < 0) === (after < 0)) return { lapStart, winding, lapTime: null };
  const fraction = before / (before - after);
  const point: Point = [start[0] + fraction * (end[0] - start[0]), start[1] + fraction * (end[1] - start[1])];
  if (!pointOnGate(point, gate, tangent, gateLength)) return { lapStart, winding, lapTime: null };
  if (before >= 0) return { lapStart, winding: lapStart !== null ? winding - 1 : winding, lapTime: null };
  const time = (steps - 1 + fraction) * dt;
  if (lapStart === null) return { lapStart: time, winding, lapTime: null };
  const nextWinding = winding + 1;
  return { lapStart, winding: nextWinding, lapTime: nextWinding === 1 ? time - lapStart : null };
}

export async function simulateBaselineCaps(
  fixture: SandboxFixture,
  caps: [number, number],
  onProgress: (progress: SimulationProgress) => void,
  setupIds: [string, string] = ["standard", "standard"],
  grips?: [number, number],
  downforceAreas?: [number, number],
  fourWheel = false,
  gearSetupIds?: [GearSetupId, GearSetupId],
  carId?: string,
  ballastKg?: [number, number],
  runCount: 1 | 2 = 2,
  driverTuning?: [DriverTuning?, DriverTuning?],
  driverCornerMemory?: [CornerMemory?, CornerMemory?],
  lineStrategies?: [LineStrategy?, LineStrategy?],
): Promise<[SandboxRun, SandboxRun?]> {
  if (fixture.schemaVersion !== 1) throw new Error("Unsupported sandbox fixture schema");
  if (fixture.centerline.points.length !== fixture.centerline.curvature.length) throw new Error("Centerline curvature length mismatch");
  if (fixture.baselinePath.samples.length < 4) throw new Error("Baseline path is missing");
  const carPreset = carId === undefined ? undefined : fixture.vehiclePresets?.[carId];
  if (carId !== undefined && (!carPreset || carPreset.schemaVersion !== 1 || carPreset.carId !== carId)) {
    throw new Error(`Unknown vehicle preset: ${carId}`);
  }
  if (carPreset && !fourWheel) throw new Error("Named-car runs require fourWheel simulation");
  const effectiveGrips = grips ?? (carPreset ? [carPreset.defaultGripMu, carPreset.defaultGripMu] as [number, number] : undefined);
  const effectiveDownforceAreas = downforceAreas ?? (carPreset
    ? [carPreset.downforceConfig.coefficientAreaM2, carPreset.downforceConfig.coefficientAreaM2] as [number, number]
    : undefined);
  if (ballastKg) {
    if (!carPreset) throw new Error("Ballast runs require an explicitly selected carId");
    if (ballastKg.length !== 2 || ballastKg.some((value) => !Number.isFinite(value) || value < 0 || value > 150 || value % 5 !== 0)) {
      throw new Error("Ballast values must be from 0 to 150 kg in 5 kg steps");
    }
  }
  const selectedGearSetupIds = gearSetupIds ?? (carPreset ? [carPreset.stockGearSetupId, carPreset.stockGearSetupId] : undefined);
  if (selectedGearSetupIds) {
    const selectedPowertrain = carPreset?.powertrainConfig ?? fixture.powertrainConfig;
    if (!selectedPowertrain) throw new Error("Gearbox runs require powertrainConfig in the fixture");
    validatePowertrainConfig(selectedPowertrain);
    if (selectedGearSetupIds.some((id) => !Object.hasOwn(selectedPowertrain.finalDriveBySetup, id))) {
      throw new Error("Unknown gearbox setup for the selected vehicle");
    }
    if (!effectiveGrips || effectiveGrips.some((mu) => !Number.isFinite(mu) || mu <= 0)) throw new Error("Gearbox runs require paired positive grip values");
    if (!(carPreset?.dynamicVehicle ?? fixture.dynamicVehicle)) throw new Error("Gearbox runs require dynamicVehicle configuration");
  }
  if (carPreset) {
    const presetValues = [carPreset.dynamicVehicle.massKg, carPreset.dynamicVehicle.yawInertiaKgM2, carPreset.peakPowerKw, carPreset.defaultGripMu, carPreset.referenceTopSpeedMps];
    if (presetValues.some((value) => !Number.isFinite(value) || value <= 0)
      || carPreset.referenceTopSpeedMps > carPreset.dynamicVehicle.maxSpeedMps
      || typeof carPreset.referenceTopSpeedSourceUrl !== "string" || carPreset.referenceTopSpeedSourceUrl.length === 0
      || !Number.isFinite(carPreset.driveForceRearFraction) || carPreset.driveForceRearFraction < 0 || carPreset.driveForceRearFraction > 1
      || carPreset.defaultGripMu > 2
      || carPreset.powertrainConfig.driveForceRearFraction !== undefined
        && Math.abs(carPreset.powertrainConfig.driveForceRearFraction - carPreset.driveForceRearFraction) > 1e-12) {
      throw new Error("Vehicle preset contains invalid physical metadata");
    }
    if (!Object.hasOwn(carPreset.powertrainConfig.finalDriveBySetup, carPreset.stockGearSetupId)) {
      throw new Error("Vehicle preset stock gearbox ID is missing from its powertrain configuration");
    }
    const reserve = carPreset.gripPlannerReserveFraction ?? fixture.gripPlannerReserveFraction ?? 0.4;
    if (!Number.isFinite(reserve) || reserve <= 0 || reserve > 1) throw new Error("Vehicle preset has an invalid gripPlannerReserveFraction");
    if (carPreset.steeringLookaheadTimeS !== undefined
      && (!Number.isFinite(carPreset.steeringLookaheadTimeS) || carPreset.steeringLookaheadTimeS < 0.25 || carPreset.steeringLookaheadTimeS > 3)) {
      throw new Error("Vehicle preset has an invalid steeringLookaheadTimeS");
    }
    if (carPreset.rollingStartSpeedMps != null
      && (!Number.isFinite(carPreset.rollingStartSpeedMps) || carPreset.rollingStartSpeedMps < 0
        || carPreset.rollingStartSpeedMps > carPreset.dynamicVehicle.maxSpeedMps)) {
      throw new Error("Vehicle preset has an invalid rollingStartSpeedMps");
    }
  }
  if (effectiveGrips || effectiveDownforceAreas || fourWheel) {
    if (effectiveDownforceAreas && !effectiveGrips) throw new Error("Downforce runs also require paired grip values");
    if (fourWheel && !effectiveGrips) throw new Error("Four-wheel runs also require paired grip values");
  }
  if (effectiveGrips) {
    if (effectiveGrips.some((mu) => !Number.isFinite(mu) || mu <= 0)) {
      throw new Error("Grip values must be finite positive numbers");
    }
    const dynamic = carPreset?.dynamicVehicle ?? fixture.dynamicVehicle;
    if (!dynamic || dynamic.schemaVersion !== 1 || dynamic.modelType !== "dynamic_single_track") {
      throw new Error("Grip simulation requires dynamicVehicle schemaVersion 1");
    }
    const dynamicValues = [
      dynamic.massKg,
      dynamic.yawInertiaKgM2,
      dynamic.frontAxleDistanceM,
      dynamic.rearAxleDistanceM,
      dynamic.frontCorneringStiffnessNPerRad,
      dynamic.rearCorneringStiffnessNPerRad,
      dynamic.maxSteeringAngleRad,
      dynamic.maxAccelerationMps2,
      dynamic.maxBrakingMps2,
      dynamic.maxSpeedMps,
      dynamic.lowSpeedTransitionStartMps,
      dynamic.lowSpeedTransitionEndMps,
    ];
    if (dynamicValues.some((value) => !Number.isFinite(value) || value <= 0)
      || dynamic.lowSpeedTransitionEndMps <= dynamic.lowSpeedTransitionStartMps) {
      throw new Error("Grip simulation has invalid dynamicVehicle values");
    }
    if (carPreset?.referenceTopSpeedMps !== undefined
      && (!Number.isFinite(carPreset.referenceTopSpeedMps)
        || carPreset.referenceTopSpeedMps <= 32
        || carPreset.referenceTopSpeedMps > dynamic.maxSpeedMps)) {
      throw new Error("Vehicle preset has invalid referenceTopSpeedMps");
    }
    const grip = carPreset?.gripConfig ?? fixture.gripConfig;
    if (!grip || grip.schemaVersion !== 1
      || !Number.isFinite(grip.gravityMps2) || grip.gravityMps2 <= 0
      || !Number.isFinite(grip.frontStaticLoadFraction)
      || grip.frontStaticLoadFraction <= 0 || grip.frontStaticLoadFraction >= 1) {
      throw new Error("Grip simulation requires valid gripConfig schemaVersion 1");
    }
    if (grip.centerOfGravityHeightM !== undefined
      && (!Number.isFinite(grip.centerOfGravityHeightM) || grip.centerOfGravityHeightM < 0)) {
      throw new Error("centerOfGravityHeightM must be finite and non-negative");
    }
    const reserve = carPreset?.gripPlannerReserveFraction ?? fixture.gripPlannerReserveFraction ?? 0.4;
    if (!Number.isFinite(reserve) || reserve <= 0 || reserve > 1) {
      throw new Error("gripPlannerReserveFraction must be finite and in (0, 1]");
    }
  }
  if (effectiveDownforceAreas) {
    const config = carPreset?.downforceConfig ?? fixture.downforceConfig;
    if (!config || config.schemaVersion !== 1
      || !Number.isFinite(config.coefficientAreaM2) || config.coefficientAreaM2 < 0
      || !Number.isFinite(config.airDensityKgM3) || config.airDensityKgM3 <= 0
      || !Number.isFinite(config.frontBalance) || config.frontBalance < 0 || config.frontBalance > 1) {
      throw new Error("Downforce runs require valid downforceConfig schemaVersion 1");
    }
    if (effectiveDownforceAreas.some((area) => !Number.isFinite(area) || area < 0)) {
      throw new Error("downforceAreas must contain finite non-negative coefficient areas");
    }
  }
  if (fourWheel) {
    const config = carPreset?.doubleTrackConfig ?? fixture.doubleTrackConfig;
    if (!config || config.schemaVersion !== 1
      || !Number.isFinite(config.frontTrackWidthM) || config.frontTrackWidthM <= 0
      || !Number.isFinite(config.rearTrackWidthM) || config.rearTrackWidthM <= 0
      || !Number.isFinite(config.frontRollDistribution)
      || config.frontRollDistribution < 0 || config.frontRollDistribution > 1) {
      throw new Error("Four-wheel runs require valid doubleTrackConfig schemaVersion 1");
    }
  }
  const first = await simulateRun(fixture, caps[0], setupIds[0], effectiveGrips?.[0], effectiveDownforceAreas?.[0], fourWheel, selectedGearSetupIds?.[0], carId, ballastKg?.[0], 0, onProgress, driverTuning?.[0], driverCornerMemory?.[0], lineStrategies?.[0]);
  if (runCount === 1) return [first];
  const second = await simulateRun(fixture, caps[1], setupIds[1], effectiveGrips?.[1], effectiveDownforceAreas?.[1], fourWheel, selectedGearSetupIds?.[1], carId, ballastKg?.[1], 1, onProgress, driverTuning?.[1], driverCornerMemory?.[1], lineStrategies?.[1]);
  return [first, second];
}
