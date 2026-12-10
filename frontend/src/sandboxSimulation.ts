export type Point = readonly [number, number];
export type ReplayFrame = [number, number, number, number, number, number, number, number];

export interface SandboxFixture {
  schemaVersion: 1;
  trackId: string;
  seed: number;
  dtS: number;
  maxSteps: number;
  track: {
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
  setups?: Record<string, RoadLoadConfig>;
  initialState: { x: number; y: number; heading: number; speed: number };
  golden?: unknown;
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
  outcome: "lap_complete" | "off_track" | "time_limit";
  lapTime: number | null;
  speedCapMps: number;
  setupId: string;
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

function buildSpeedProfile(fixture: SandboxFixture, speedCap: number): number[] {
  const samples = fixture.baselinePath.samples;
  const count = samples.length - 1;
  const distances = samples.slice(0, count).map((sample, index) => samples[index + 1].s - sample.s);
  const speeds = samples.slice(0, count).map((sample) => {
    const curveLimit = sample.curvature === 0
      ? speedCap
      : Math.sqrt(LATERAL_ACCELERATION_MPS2 / Math.abs(sample.curvature));
    return Math.min(speedCap, curveLimit);
  });

  for (let iteration = 0; iteration < 1000; iteration += 1) {
    let changed = false;
    for (let index = 0; index < count; index += 1) {
      const next = (index + 1) % count;
      const candidate = Math.sqrt(speeds[index] ** 2 + 2 * fixture.vehicle.maxAccelerationMps2 * distances[index]);
      if (candidate < speeds[next] - 1e-12) {
        speeds[next] = candidate;
        changed = true;
      }
    }
    for (let index = count - 1; index >= 0; index -= 1) {
      const next = (index + 1) % count;
      const candidate = Math.sqrt(speeds[next] ** 2 + 2 * fixture.vehicle.maxBrakingMps2 * distances[index]);
      if (candidate < speeds[index] - 1e-12) {
        speeds[index] = candidate;
        changed = true;
      }
    }
    if (!changed) return [...speeds, speeds[0]];
  }
  throw new Error("Speed profile did not converge");
}

function project(point: Point, points: Point[], arcLengths: number[]): ProjectedPoint {
  let bestDistance = Number.POSITIVE_INFINITY;
  let bestX = 0;
  let bestY = 0;
  let bestS = 0;
  let bestSegment = 0;
  for (let index = 0; index < points.length; index += 1) {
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
  index: 0 | 1,
  onProgress: (progress: SimulationProgress) => void,
): Promise<SandboxRun> {
  if (!(speedCap >= 12 && speedCap <= 32)) throw new Error("Speed caps must be from 12 to 32 m/s");
  const points = fixture.centerline.points;
  const cumulative = [0];
  for (let i = 0; i < points.length; i += 1) {
    const next = points[(i + 1) % points.length];
    cumulative.push(cumulative[i] + Math.hypot(next[0] - points[i][0], next[1] - points[i][1]));
  }
  const trackLength = cumulative[cumulative.length - 1];
  const curvature = [...fixture.centerline.curvature, fixture.centerline.curvature[0]];
  const pathSamples = fixture.baselinePath.samples;
  const pathS = pathSamples.map((sample) => sample.s);
  const pathSpeed = buildSpeedProfile(fixture, speedCap);
  const vehicle = fixture.vehicle;
  const roadLoad = roadLoadForSetup(fixture, setupId);
  const gate = fixture.track.gate.line;
  const gateDx = gate[1][0] - gate[0][0];
  const gateDy = gate[1][1] - gate[0][1];
  const gateLength = Math.hypot(gateDx, gateDy);
  const tangent: Point = [gateDx / gateLength, gateDy / gateLength];
  const forward = fixture.track.gate.forward;
  const orientation = -tangent[1] * forward[0] + tangent[0] * forward[1] > 0 ? 1 : -1;
  const normal: Point = [-tangent[1] * orientation, tangent[0] * orientation];
  const start = fixture.initialState;
  let state: State = { ...start };
  let projection = project([state.x, state.y], points, cumulative);
  const initialSide = gateSide([state.x, state.y], gate[0], normal);
  let lapStart = initialSide === 0 && pointOnGate([state.x, state.y], gate, tangent, gateLength) ? 0 : null;
  let winding = 0;
  let progress = 0;
  let steps = 0;
  let outcome: SandboxRun["outcome"] = "time_limit";
  let lapTime: number | null = null;
  const frames: ReplayFrame[] = [[0, round(state.x, 3), round(state.y, 3), round(state.heading, 5), round(state.speed, 3), 0, 0, 0]];

  while (steps < fixture.maxSteps) {
    const arcLength = positiveModulo(progress, pathSamples[pathSamples.length - 1].s);
    const targetSpeed = interpolate(arcLength, pathS, pathSpeed);
    const [offset, headingError, upcomingCurvature] = observationFeatures(fixture, state, projection, cumulative, trackLength, curvature);
    const normalizedSpeed = Math.fround(state.speed / speedCap) * speedCap;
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
    const steeringAction = Math.fround(Math.max(-1, Math.min(1, desiredSteering / vehicle.maxSteeringAngleRad)));
    const acceleration = SPEED_GAIN_PER_S * (targetSpeed - normalizedSpeed)
      + roadLoadAcceleration(targetSpeed, roadLoad);
    const accelLimit = acceleration >= 0 ? vehicle.maxAccelerationMps2 : vehicle.maxBrakingMps2;
    const longitudinalAction = Math.fround(Math.max(-1, Math.min(1, acceleration / accelLimit)));
    const steering = steeringAction * vehicle.maxSteeringAngleRad;
    const commandedAcceleration = longitudinalAction * accelLimit;
    const longitudinalLoad = roadLoadAcceleration(state.speed, roadLoad);
    const speed = Math.min(speedCap, Math.max(0, state.speed + (commandedAcceleration - longitudinalLoad) * fixture.dtS));
    const heading = wrapAngle(state.heading + (speed / vehicle.wheelbaseM) * Math.tan(steering) * fixture.dtS);
    const next: State = {
      x: state.x + speed * Math.cos(heading) * fixture.dtS,
      y: state.y + speed * Math.sin(heading) * fixture.dtS,
      heading,
      speed,
    };
    steps += 1;
    const movementStart: Point = [state.x, state.y];
    const movementEnd: Point = [next.x, next.y];
    const nextProjection = project(movementEnd, points, cumulative);

    if (!corridorCoversSegment(movementStart, movementEnd, fixture.track.outer, fixture.track.inner)) {
      outcome = "off_track";
      state = next;
      frames.push([round(steps * fixture.dtS, 1), round(state.x, 3), round(state.y, 3), round(state.heading, 5), round(state.speed, 3), round(Math.max(longitudinalAction, 0), 3), round(Math.max(-longitudinalAction, 0), 3), round(progress, 3)]);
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
    frames.push([round(steps * fixture.dtS, 1), round(state.x, 3), round(state.y, 3), round(state.heading, 5), round(state.speed, 3), round(Math.max(longitudinalAction, 0), 3), round(Math.max(-longitudinalAction, 0), 3), round(progress, 3)]);
    if (outcome === "lap_complete") break;

    if (steps % PROGRESS_INTERVAL_STEPS === 0) {
      onProgress({ index, fraction: steps / fixture.maxSteps });
      await new Promise<void>((resume) => setTimeout(resume, 0));
    }
  }
  onProgress({ index, fraction: 1 });
  return {
    label: `Centreline baseline · ${speedCap} m/s · ${setupId}`,
    outcome,
    lapTime,
    speedCapMps: speedCap,
    setupId,
    frames,
  };
}

function roadLoadForSetup(fixture: SandboxFixture, setupId: string): RoadLoadConfig | undefined {
  const config = fixture.setups?.[setupId];
  if (!config) {
    if (!fixture.setups && setupId === "standard") return undefined;
    throw new Error(`Unknown road-load setup: ${setupId}`);
  }
  const values = [
    config.massKg,
    config.gravityMps2,
    config.airDensityKgM3,
    config.dragCoefficient,
    config.frontalAreaM2,
    config.rollingResistanceCoefficient,
  ];
  if (config.schemaVersion !== 1
    || values.some((value) => !Number.isFinite(value))
    || !(config.massKg > 0)
    || !(config.gravityMps2 > 0)
    || !(config.airDensityKgM3 > 0)
    || !(config.dragCoefficient >= 0)
    || !(config.frontalAreaM2 > 0)
    || !(config.rollingResistanceCoefficient >= 0)) {
    throw new Error(`Invalid road-load setup: ${setupId}`);
  }
  return config;
}

function roadLoadAcceleration(speedMps: number, config: RoadLoadConfig | undefined): number {
  if (!config || speedMps <= 0) return 0;
  const aerodynamicForceN = 0.5 * config.airDensityKgM3 * config.dragCoefficient
    * config.frontalAreaM2 * speedMps ** 2;
  const rollingResistanceN = config.rollingResistanceCoefficient * config.massKg * config.gravityMps2;
  return (aerodynamicForceN + rollingResistanceN) / config.massKg;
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
): Promise<[SandboxRun, SandboxRun]> {
  if (fixture.schemaVersion !== 1) throw new Error("Unsupported sandbox fixture schema");
  if (fixture.centerline.points.length !== fixture.centerline.curvature.length) throw new Error("Centerline curvature length mismatch");
  if (fixture.baselinePath.samples.length < 4) throw new Error("Baseline path is missing");
  const first = await simulateRun(fixture, caps[0], setupIds[0], 0, onProgress);
  const second = await simulateRun(fixture, caps[1], setupIds[1], 1, onProgress);
  return [first, second];
}
