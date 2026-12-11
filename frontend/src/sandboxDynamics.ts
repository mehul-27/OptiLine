/** Browser mirror of the Python M3.1 single-track model with optional
 * static-load combined-slip tyre limits. */
export interface DynamicVehicleConfig {
  schemaVersion: 1;
  name: string;
  modelType: "dynamic_single_track";
  massKg: number;
  yawInertiaKgM2: number;
  frontAxleDistanceM: number;
  rearAxleDistanceM: number;
  frontCorneringStiffnessNPerRad: number;
  rearCorneringStiffnessNPerRad: number;
  maxSteeringAngleRad: number;
  maxAccelerationMps2: number;
  maxBrakingMps2: number;
  maxSpeedMps: number;
  lowSpeedTransitionStartMps: number;
  lowSpeedTransitionEndMps: number;
}

export function wheelbaseM(vehicle: DynamicVehicleConfig): number {
  return vehicle.frontAxleDistanceM + vehicle.rearAxleDistanceM;
}

export interface GripConfig {
  schemaVersion: 1;
  gravityMps2: number;
  frontStaticLoadFraction: number;
  centerOfGravityHeightM?: number;
  loadSensitivityExponent?: number;
  referenceMassKg?: number | null;
}

export interface DownforceConfig {
  schemaVersion: 1;
  coefficientAreaM2: number;
  frontBalance: number;
  airDensityKgM3: number;
}

export interface DoubleTrackConfig {
  schemaVersion: 1;
  frontTrackWidthM: number;
  rearTrackWidthM: number;
  frontRollDistribution: number;
  /** Rear fraction of positive commanded drive force; braking remains split equally. */
  driveForceRearFraction?: number;
}

export interface DynamicState {
  x: number;
  y: number;
  heading: number;
  vx: number;
  vy: number;
  yawRate: number;
}

export interface DynamicControl {
  steering: number;
  acceleration: number;
}

export interface AxleUtilization {
  front: number;
  rear: number;
}

type Derivative = [number, number, number, number, number, number];

export interface AxleNormalLoads {
  frontLoadN: number;
  rearLoadN: number;
  totalDownforceN: number;
}

interface TireForceResult extends AxleNormalLoads {
  fx: number;
  fyFront: number;
  fyRear: number;
  frontUtil: number;
  rearUtil: number;
}

export type WheelValues = [number, number, number, number];

interface FourWheelResult extends AxleNormalLoads {
  fx: number;
  fy: number;
  yawMoment: number;
  wheelLoadsN: WheelValues;
  wheelUtilization: WheelValues;
}

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const wrap = (x: number) => ((x + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;

function rawTireDemands(state: DynamicState, control: DynamicControl, vehicle: DynamicVehicleConfig, grip: GripConfig) {
  const { massKg: m, frontAxleDistanceM: lf, rearAxleDistanceM: lr } = vehicle;
  const fxCommand = m * control.acceleration;
  const frontFxRaw = fxCommand * grip.frontStaticLoadFraction;
  const rearFxRaw = fxCommand * (1 - grip.frontStaticLoadFraction);
  const frontSlip = control.steering - Math.atan2(state.vy + wheelbaseM(vehicle) * state.yawRate, Math.max(state.vx, 0));
  const rearSlip = -Math.atan2(state.vy, Math.max(state.vx, 0));
  const frontFyRaw = vehicle.frontCorneringStiffnessNPerRad * frontSlip;
  const rearFyRaw = vehicle.rearCorneringStiffnessNPerRad * rearSlip;
  return { frontFxRaw, rearFxRaw, frontFyRaw, rearFyRaw };
}

function clipAxle(fx: number, fy: number, capacity: number, mu: number): { fx: number; fy: number; utilization: number } {
  const limited = limitCombinedTireForce(fx, fy, mu * Math.max(capacity, 0));
  return { fx: limited.fxN, fy: limited.fyN, utilization: limited.utilization };
}

function loadSensitiveCapacityN(normalLoadN: number, mu: number, exponent = 0, referenceLoadN = normalLoadN): number {
  if (normalLoadN <= 0) return 0;
  if (exponent === 0) return mu * normalLoadN;
  const relativeLoad = Math.max(normalLoadN / Math.max(referenceLoadN, 1e-9), 0.1);
  const multiplier = clamp(relativeLoad ** -exponent, 0.5, 1.5);
  return mu * multiplier * normalLoadN;
}

export function limitCombinedTireForce(fxN: number, fyN: number, forceLimitN: number): { fxN: number; fyN: number; utilization: number } {
  const forceNorm = Math.hypot(fxN, fyN);
  if (forceLimitN <= 0) return { fxN: 0, fyN: 0, utilization: 0 };
  if (forceNorm > forceLimitN && forceNorm > 0) {
    const scale = forceLimitN / forceNorm;
    return { fxN: fxN * scale, fyN: fyN * scale, utilization: 1 };
  }
  return { fxN, fyN, utilization: forceNorm / forceLimitN };
}

export function effectiveGripCoefficient(
  normalLoadN: number,
  grip: GripConfig,
  mu = 1,
): number {
  const referenceWheelLoadN = referenceWheelLoad(grip, normalLoadN);
  return normalLoadN > 0
    ? loadSensitiveCapacityN(normalLoadN, mu, grip.loadSensitivityExponent, referenceWheelLoadN) / normalLoadN
    : 0;
}

function referenceWheelLoad(grip: GripConfig, fallbackLoadN: number): number {
  const mass = grip.referenceMassKg;
  if (typeof mass === "number" && Number.isFinite(mass) && mass > 0) return mass * grip.gravityMps2 / 4;
  if ((grip.loadSensitivityExponent ?? 0) > 0) {
    throw new RangeError("Load-sensitive tyre grip requires a fixed referenceMassKg");
  }
  return fallbackLoadN;
}

export function wheelGripCapacityN(normalLoadN: number, grip: GripConfig, mu = 1): number {
  const referenceWheelLoadN = referenceWheelLoad(grip, normalLoadN);
  return loadSensitiveCapacityN(normalLoadN, mu, grip.loadSensitivityExponent, referenceWheelLoadN);
}

function computeTireForces(
  state: DynamicState,
  control: DynamicControl,
  vehicle: DynamicVehicleConfig,
  grip: GripConfig,
  mu: number,
  downforce?: DownforceConfig,
): TireForceResult {
  const { massKg: m, frontAxleDistanceM: lf, rearAxleDistanceM: lr } = vehicle;
  const demand = rawTireDemands(state, control, vehicle, grip);
  const totalDownforceN = downforce
    ? 0.5 * downforce.airDensityKgM3 * downforce.coefficientAreaM2 * Math.max(state.vx, 0) ** 2
    : 0;
  const staticFrontN = m * grip.gravityMps2 * grip.frontStaticLoadFraction;
  const staticRearN = m * grip.gravityMps2 * (1 - grip.frontStaticLoadFraction);
  const aeroFrontN = totalDownforceN * (downforce?.frontBalance ?? grip.frontStaticLoadFraction);
  const aeroRearN = totalDownforceN - aeroFrontN;
  let frontLoadN = staticFrontN + aeroFrontN;
  let rearLoadN = staticRearN + aeroRearN;

  const centerOfGravityHeightM = grip.centerOfGravityHeightM ?? 0;
  if (downforce && centerOfGravityHeightM > 0) {
    const preliminaryFront = clipAxle(demand.frontFxRaw, demand.frontFyRaw, frontLoadN, mu);
    const preliminaryRear = clipAxle(demand.rearFxRaw, demand.rearFyRaw, rearLoadN, mu);
    const c = Math.cos(control.steering);
    const s = Math.sin(control.steering);
    const provisionalBodyFx = preliminaryFront.fx * c - preliminaryFront.fy * s + preliminaryRear.fx;
    const accelerationX = provisionalBodyFx / m;
    const rawTransferN = m * accelerationX * centerOfGravityHeightM / (lf + lr);
    const transferN = clamp(rawTransferN, -rearLoadN, frontLoadN);
    frontLoadN -= transferN;
    rearLoadN += transferN;
  }

  const front = clipAxle(demand.frontFxRaw, demand.frontFyRaw, frontLoadN, mu);
  const rear = clipAxle(demand.rearFxRaw, demand.rearFyRaw, rearLoadN, mu);
  const c = Math.cos(control.steering);
  const s = Math.sin(control.steering);
  return {
    fx: front.fx * c - front.fy * s + rear.fx,
    fyFront: front.fx * s + front.fy * c,
    fyRear: rear.fy,
    frontUtil: front.utilization,
    rearUtil: rear.utilization,
    frontLoadN,
    rearLoadN,
    totalDownforceN,
  };
}

/** Shared quasi-static load transfer for predicted and measured body forces. */
export function transferredWheelLoads(
  frontBase: number, rearBase: number, preliminaryFx: number, preliminaryFy: number,
  vehicle: DynamicVehicleConfig, grip: GripConfig, doubleTrack: DoubleTrackConfig,
): WheelValues {
  const wheelbase = wheelbaseM(vehicle);
  const mass = vehicle.massKg;
  const transferXRaw = preliminaryFx * (grip.centerOfGravityHeightM ?? 0) / wheelbase;
  const transferX = clamp(transferXRaw, -rearBase, frontBase);
  const loadedFrontBase = frontBase - transferX;
  const loadedRearBase = rearBase + transferX;
  const lateralMoment = mass * (preliminaryFy / mass) * (grip.centerOfGravityHeightM ?? 0);
  const transferFrontRaw = doubleTrack.frontRollDistribution * lateralMoment / doubleTrack.frontTrackWidthM;
  const transferRearRaw = (1 - doubleTrack.frontRollDistribution) * lateralMoment / doubleTrack.rearTrackWidthM;
  const transferFront = clamp(transferFrontRaw, -loadedFrontBase / 2, loadedFrontBase / 2);
  const transferRear = clamp(transferRearRaw, -loadedRearBase / 2, loadedRearBase / 2);
  return [
    loadedFrontBase / 2 - transferFront,
    loadedFrontBase / 2 + transferFront,
    loadedRearBase / 2 - transferRear,
    loadedRearBase / 2 + transferRear,
  ];
}

function computeFourWheelForces(
  state: DynamicState,
  control: DynamicControl,
  vehicle: DynamicVehicleConfig,
  grip: GripConfig,
  mu: number,
  doubleTrack: DoubleTrackConfig,
  downforce?: DownforceConfig,
): FourWheelResult {
  const wheelbase = wheelbaseM(vehicle);
  const { massKg: mass, frontAxleDistanceM: lf, rearAxleDistanceM: lr } = vehicle;
  const yFront = doubleTrack.frontTrackWidthM / 2;
  const yRear = doubleTrack.rearTrackWidthM / 2;
  const yPositions: WheelValues = [yFront, -yFront, yRear, -yRear];
  const xFromRear: WheelValues = [wheelbase, wheelbase, 0, 0];
  const xFromCg: WheelValues = [lf, lf, -lr, -lr];
  const cornering: WheelValues = [
    vehicle.frontCorneringStiffnessNPerRad / 2,
    vehicle.frontCorneringStiffnessNPerRad / 2,
    vehicle.rearCorneringStiffnessNPerRad / 2,
    vehicle.rearCorneringStiffnessNPerRad / 2,
  ];
  const rearDriveFraction = control.acceleration > 0
    ? doubleTrack.driveForceRearFraction ?? 0.5
    : 0.5;
  const frontFx = mass * control.acceleration * (1 - rearDriveFraction) / 2;
  const rearFx = mass * control.acceleration * rearDriveFraction / 2;
  const demandFx: WheelValues = [frontFx, frontFx, rearFx, rearFx];
  const demandFy: WheelValues = [0, 0, 0, 0];
  for (let i = 0; i < 4; i += 1) {
    const vxWheel = state.vx - state.yawRate * yPositions[i];
    const vyWheel = state.vy + xFromRear[i] * state.yawRate;
    const slip = i < 2
      ? control.steering - Math.atan2(vyWheel, Math.max(vxWheel, 0))
      : -Math.atan2(vyWheel, Math.max(vxWheel, 0));
    demandFy[i] = cornering[i] * slip;
  }

  const downforceN = downforce
    ? 0.5 * downforce.airDensityKgM3 * downforce.coefficientAreaM2 * Math.max(state.vx, 0) ** 2
    : 0;
  const frontBase = mass * grip.gravityMps2 * grip.frontStaticLoadFraction
    + downforceN * (downforce?.frontBalance ?? grip.frontStaticLoadFraction);
  const rearBase = mass * grip.gravityMps2 * (1 - grip.frontStaticLoadFraction)
    + downforceN * (1 - (downforce?.frontBalance ?? grip.frontStaticLoadFraction));

  const tireBodyForces = (loads: WheelValues) => {
    const fx: WheelValues = [0, 0, 0, 0];
    const fy: WheelValues = [0, 0, 0, 0];
    const util: WheelValues = [0, 0, 0, 0];
    for (let i = 0; i < 4; i += 1) {
      const forceLimit = wheelGripCapacityN(loads[i], grip, mu);
      const clipped = limitCombinedTireForce(demandFx[i], demandFy[i], forceLimit);
      util[i] = clipped.utilization;
      if (i < 2) {
        const c = Math.cos(control.steering);
        const s = Math.sin(control.steering);
        fx[i] = clipped.fxN * c - clipped.fyN * s;
        fy[i] = clipped.fxN * s + clipped.fyN * c;
      } else {
        fx[i] = clipped.fxN;
        fy[i] = clipped.fyN;
      }
    }
    return { fx, fy, util };
  };

  const preliminaryLoads: WheelValues = [frontBase / 2, frontBase / 2, rearBase / 2, rearBase / 2];
  const preliminary = tireBodyForces(preliminaryLoads);
  const preliminaryFx = preliminary.fx.reduce((sum, value) => sum + value, 0);
  const preliminaryFy = preliminary.fy.reduce((sum, value) => sum + value, 0);
  const wheelLoadsN = transferredWheelLoads(frontBase, rearBase, preliminaryFx, preliminaryFy, vehicle, grip, doubleTrack);
  const actual = tireBodyForces(wheelLoadsN);
  const fx = actual.fx.reduce((sum, value) => sum + value, 0);
  const fy = actual.fy.reduce((sum, value) => sum + value, 0);
  let yawMoment = 0;
  for (let i = 0; i < 4; i += 1) yawMoment += xFromCg[i] * actual.fy[i] - yPositions[i] * actual.fx[i];
  return {
    fx,
    fy,
    yawMoment,
    wheelLoadsN,
    wheelUtilization: actual.util,
    frontLoadN: wheelLoadsN[0] + wheelLoadsN[1],
    rearLoadN: wheelLoadsN[2] + wheelLoadsN[3],
    totalDownforceN: downforceN,
  };
}

export function axleNormalLoads(
  state: DynamicState,
  control: DynamicControl,
  vehicle: DynamicVehicleConfig,
  grip: GripConfig,
  mu: number,
  downforce?: DownforceConfig,
  doubleTrack?: DoubleTrackConfig,
): AxleNormalLoads {
  if (doubleTrack) {
    const f = computeFourWheelForces(state, control, vehicle, grip, mu, doubleTrack, downforce);
    return { frontLoadN: f.frontLoadN, rearLoadN: f.rearLoadN, totalDownforceN: f.totalDownforceN };
  }
  const f = computeTireForces(state, control, vehicle, grip, mu, downforce);
  return { frontLoadN: f.frontLoadN, rearLoadN: f.rearLoadN, totalDownforceN: f.totalDownforceN };
}

export function axleUtilization(state: DynamicState, control: DynamicControl, vehicle: DynamicVehicleConfig, grip: GripConfig, mu: number, downforce?: DownforceConfig, doubleTrack?: DoubleTrackConfig): AxleUtilization {
  if (doubleTrack) {
    const f = computeFourWheelForces(state, control, vehicle, grip, mu, doubleTrack, downforce);
    return { front: Math.max(f.wheelUtilization[0], f.wheelUtilization[1]), rear: Math.max(f.wheelUtilization[2], f.wheelUtilization[3]) };
  }
  const f = computeTireForces(state, control, vehicle, grip, mu, downforce);
  return { front: f.frontUtil, rear: f.rearUtil };
}

export function wheelNormalLoads(
  state: DynamicState,
  control: DynamicControl,
  vehicle: DynamicVehicleConfig,
  grip: GripConfig,
  mu: number,
  doubleTrack: DoubleTrackConfig,
  downforce?: DownforceConfig,
): WheelValues {
  return computeFourWheelForces(state, control, vehicle, grip, mu, doubleTrack, downforce).wheelLoadsN;
}

export function wheelUtilization(
  state: DynamicState,
  control: DynamicControl,
  vehicle: DynamicVehicleConfig,
  grip: GripConfig,
  mu: number,
  doubleTrack: DoubleTrackConfig,
  downforce?: DownforceConfig,
): WheelValues {
  return computeFourWheelForces(state, control, vehicle, grip, mu, doubleTrack, downforce).wheelUtilization;
}

function derivative(q: DynamicState, control: DynamicControl, vehicle: DynamicVehicleConfig, grip: GripConfig, mu: number, roadLoad: (speedMps: number) => number, downforce?: DownforceConfig, doubleTrack?: DoubleTrackConfig): Derivative {
  if (doubleTrack) {
    const f = computeFourWheelForces(q, control, vehicle, grip, mu, doubleTrack, downforce);
    const yawAcc = f.yawMoment / vehicle.yawInertiaKgM2;
    const vxSafe = Math.max(q.vx, 0);
    return [
      vxSafe * Math.cos(q.heading) - q.vy * Math.sin(q.heading),
      vxSafe * Math.sin(q.heading) + q.vy * Math.cos(q.heading),
      q.yawRate,
      f.fx / vehicle.massKg - roadLoad(vxSafe) + q.yawRate * q.vy + q.yawRate ** 2 * vehicle.rearAxleDistanceM,
      f.fy / vehicle.massKg - q.yawRate * vxSafe - yawAcc * vehicle.rearAxleDistanceM,
      yawAcc,
    ];
  }
  const f = computeTireForces(q, control, vehicle, grip, mu, downforce);
  const yawAcc = (vehicle.frontAxleDistanceM * f.fyFront - vehicle.rearAxleDistanceM * f.fyRear) / vehicle.yawInertiaKgM2;
  const vxSafe = Math.max(q.vx, 0);
  return [
    vxSafe * Math.cos(q.heading) - q.vy * Math.sin(q.heading),
    vxSafe * Math.sin(q.heading) + q.vy * Math.cos(q.heading),
    q.yawRate,
    (f.fx / vehicle.massKg) - roadLoad(Math.max(q.vx, 0)) + q.yawRate * q.vy + q.yawRate ** 2 * vehicle.rearAxleDistanceM,
    (f.fyFront + f.fyRear) / vehicle.massKg - q.yawRate * vxSafe - yawAcc * vehicle.rearAxleDistanceM,
    yawAcc,
  ];
}

function plus(q: DynamicState, d: Derivative, scale: number): DynamicState {
  return { x: q.x + scale * d[0], y: q.y + scale * d[1], heading: q.heading + scale * d[2], vx: q.vx + scale * d[3], vy: q.vy + scale * d[4], yawRate: q.yawRate + scale * d[5] };
}

export function dynamicGripStep(
  state: DynamicState,
  control: DynamicControl,
  vehicle: DynamicVehicleConfig,
  grip: GripConfig,
  mu: number,
  dtS: number,
  roadLoad: (speedMps: number) => number,
  downforce?: DownforceConfig,
  doubleTrack?: DoubleTrackConfig,
): DynamicState {
  const n = Math.ceil(dtS / 0.02);
  const h = dtS / n;
  let q = state;
  for (let i = 0; i < n; i += 1) {
    // Evaluate road resistance from stage v_x independently at each RK4 stage.
    const k1 = derivative(q, control, vehicle, grip, mu, roadLoad, downforce, doubleTrack);
    const k2 = derivative(plus(q, k1, h / 2), control, vehicle, grip, mu, roadLoad, downforce, doubleTrack);
    const k3 = derivative(plus(q, k2, h / 2), control, vehicle, grip, mu, roadLoad, downforce, doubleTrack);
    const k4 = derivative(plus(q, k3, h), control, vehicle, grip, mu, roadLoad, downforce, doubleTrack);
    q = {
      x: q.x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
      y: q.y + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
      heading: wrap(q.heading + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])),
      vx: clamp(q.vx + h / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]), 0, vehicle.maxSpeedMps),
      vy: q.vy + h / 6 * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4]),
      yawRate: q.yawRate + h / 6 * (k1[5] + 2 * k2[5] + 2 * k3[5] + k4[5]),
    };
  }
  return q;
}

export function lowSpeedBlend(speedMps: number, vehicle: DynamicVehicleConfig): number {
  if (speedMps <= vehicle.lowSpeedTransitionStartMps) return 0;
  if (speedMps >= vehicle.lowSpeedTransitionEndMps) return 1;
  const u = (speedMps - vehicle.lowSpeedTransitionStartMps) / (vehicle.lowSpeedTransitionEndMps - vehicle.lowSpeedTransitionStartMps);
  return u * u * (3 - 2 * u);
}

export function blendState(kinematic: DynamicState, dynamic: DynamicState, blend: number): DynamicState {
  const dh = wrap(dynamic.heading - kinematic.heading);
  return {
    x: (1 - blend) * kinematic.x + blend * dynamic.x,
    y: (1 - blend) * kinematic.y + blend * dynamic.y,
    heading: wrap(kinematic.heading + blend * dh),
    vx: clamp((1 - blend) * kinematic.vx + blend * dynamic.vx, 0, Infinity),
    vy: blend * dynamic.vy,
    yawRate: (1 - blend) * kinematic.yawRate + blend * dynamic.yawRate,
  };
}

export function staticGripLateralAccel(mu: number, gravityMps2: number): number {
  return mu * gravityMps2;
}
