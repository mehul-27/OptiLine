import {
  wheelGripCapacityN, transferredWheelLoads, wheelbaseM,
  type DownforceConfig,
  type DoubleTrackConfig,
  type DynamicVehicleConfig,
  type GripConfig,
} from "./sandboxDynamics.ts";

export interface WheelPlannerSample {
  s: number;
  x: number;
  y: number;
  curvature: number;
}

export interface WheelSpeedProfileOptions {
  samples: readonly WheelPlannerSample[];
  speedCapMps: number;
  vehicle: DynamicVehicleConfig;
  grip: GripConfig;
  mu: number;
  doubleTrack: DoubleTrackConfig;
  downforce?: DownforceConfig;
  reserveFraction?: number;
  /** Local driver/corner-learning multiplier on target speed. */
  localSpeedScale?: (distanceM: number) => number;
  /** Powertrain-limited positive acceleration at the supplied speed. */
  availableAcceleration?: (speedMps: number) => number;
  /** Drag and rolling resistance as a positive deceleration. */
  roadLoadAcceleration?: (speedMps: number) => number;
  maxIterations?: number;
}

/** Test the requested body accelerations directly. At steady yaw, each axle
 * supplies lateral force in proportion to its opposite moment arm. Wheel
 * longitudinal demand follows the runtime drive split and equal braking. */
function feasible(options: WheelSpeedProfileOptions, speed: number, curvature: number, ax: number, share: number) {
  const { vehicle, grip, mu, downforce, doubleTrack } = options;
  const mass = vehicle.massKg;
  const aero = downforce ? 0.5 * downforce.airDensityKgM3 * downforce.coefficientAreaM2 * speed ** 2 : 0;
  const front = mass * grip.gravityMps2 * grip.frontStaticLoadFraction + aero * (downforce?.frontBalance ?? 0);
  const rear = mass * grip.gravityMps2 + aero - front;
  const fx = mass * ax;
  const fy = mass * speed ** 2 * curvature;
  const loads = transferredWheelLoads(front, rear, fx, fy, vehicle, grip, doubleTrack);
  const driveRear = ax > 0 ? doubleTrack.driveForceRearFraction ?? 0.5 : 0.5;
  const frontShare = vehicle.rearAxleDistanceM / wheelbaseM(vehicle);
  for (const axle of [0, 2]) {
    const longitudinal = fx * (axle === 0 ? 1 - driveRear : driveRear) / 2;
    const demand = Math.abs(fy) * (axle === 0 ? frontShare : 1 - frontShare);
    let lateral = 0;
    for (let i = axle; i < axle + 2; i++) {
      const limit = wheelGripCapacityN(loads[i], grip, mu);
      if (Math.abs(longitudinal) > limit) return false;
      const remaining = Math.sqrt(Math.max(0, limit ** 2 - longitudinal ** 2));
      // Equal left/right linear stiffness in the plant. Avoid assuming
      // the outside tyre can absorb the inside tyre's full shortfall.
      if (demand / 2 > remaining) return false;
      lateral += remaining;
    }
    if (demand > lateral * share) return false;
  }
  return true;
}

function largestFeasible(high: number, test: (value: number) => boolean) {
  if (test(high)) return high;
  let low = 0;
  for (let iteration = 0; iteration < 20; iteration++) {
    const mid = (low + high) / 2;
    if (test(mid)) low = mid;
    else high = mid;
  }
  return low;
}

/** The driver's target reserves lateral grip. Longitudinal actions can use
 * the remaining physical capacity, subject to gearing and brake hardware. */
export function buildWheelSpeedProfile(options: WheelSpeedProfileOptions): number[] {
  const { samples, vehicle, speedCapMps } = options;
  const count = samples.length - 1;
  if (count < 3 || !(speedCapMps > 0) || !(options.mu > 0)) throw new RangeError("Invalid wheel planner inputs");
  const points = samples.slice(0, count);
  const spacing = points.map((sample, i) => samples[i + 1].s - sample.s);
  if (spacing.some(ds => !(ds > 0))) throw new RangeError("Path distances must increase");
  const speeds = points.map(({ curvature, s }) => {
    const limitAt = (share: number) => largestFeasible(speedCapMps, speed =>
      feasible(options, speed, curvature, 0, share));
    const target = limitAt(options.reserveFraction ?? 1);
    const scale = options.localSpeedScale?.(s) ?? 1;
    // Even if an inside wheel already limits the target, a learned slowdown
    // must still take effect. Faster probes must stay physically feasible.
    return scale <= 1 ? target * scale : Math.min(target * scale, limitAt(1));
  });
  function longitudinal(i: number, braking: boolean) {
    const speed = speeds[i];
    const hardware = braking ? vehicle.maxBrakingMps2 :
      Math.min(vehicle.maxAccelerationMps2, options.availableAcceleration?.(speed) ?? Infinity);
    const force = largestFeasible(hardware, value =>
      feasible(options, speed, samples[i].curvature, braking ? -value : value, 1));
    const resistance = options.roadLoadAcceleration?.(speed) ?? 0;
    return Math.max(0, braking ? force + resistance : force - resistance);
  }

  for (let iteration = 0; iteration < (options.maxIterations ?? 80); iteration++) {
    let changed = false;
    for (let i = 0; i < count; i++) {
      const next = (i + 1) % count;
      if (speeds[next] <= speeds[i]) continue;
      const limit = Math.sqrt(speeds[i] ** 2 + 2 * longitudinal(i, false) * spacing[i]);
      if (limit < speeds[next] - 1e-8) { speeds[next] = limit; changed = true; }
    }
    for (let i = count - 1; i >= 0; i--) {
      const next = (i + 1) % count;
      if (speeds[i] <= speeds[next]) continue;
      const limit = Math.sqrt(speeds[next] ** 2 + 2 * longitudinal(next, true) * spacing[i]);
      if (limit < speeds[i] - 1e-8) { speeds[i] = limit; changed = true; }
    }
    if (!changed) return [...speeds, speeds[0]];
  }
  throw new Error("Wheel speed profile did not converge");
}
