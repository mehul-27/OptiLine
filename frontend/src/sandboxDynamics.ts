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
}

export interface DownforceConfig {
  schemaVersion: 1;
  coefficientAreaM2: number;
  frontBalance: number;
  airDensityKgM3: number;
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
  const forceNorm = Math.hypot(fx, fy);
  const forceLimit = mu * Math.max(capacity, 0);
  if (forceLimit <= 0) return { fx: 0, fy: 0, utilization: 0 };
  if (forceNorm > forceLimit && forceNorm > 0) {
    const scale = forceLimit / forceNorm;
    return { fx: fx * scale, fy: fy * scale, utilization: 1 };
  }
  return { fx, fy, utilization: forceLimit > 0 ? forceNorm / forceLimit : 0 };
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

export function axleNormalLoads(
  state: DynamicState,
  control: DynamicControl,
  vehicle: DynamicVehicleConfig,
  grip: GripConfig,
  mu: number,
  downforce?: DownforceConfig,
): AxleNormalLoads {
  const f = computeTireForces(state, control, vehicle, grip, mu, downforce);
  return { frontLoadN: f.frontLoadN, rearLoadN: f.rearLoadN, totalDownforceN: f.totalDownforceN };
}

export function axleUtilization(state: DynamicState, control: DynamicControl, vehicle: DynamicVehicleConfig, grip: GripConfig, mu: number, downforce?: DownforceConfig): AxleUtilization {
  const f = computeTireForces(state, control, vehicle, grip, mu, downforce);
  return { front: f.frontUtil, rear: f.rearUtil };
}

function derivative(q: DynamicState, control: DynamicControl, vehicle: DynamicVehicleConfig, grip: GripConfig, mu: number, roadLoad: (speedMps: number) => number, downforce?: DownforceConfig): Derivative {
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
): DynamicState {
  const n = Math.ceil(dtS / 0.02);
  const h = dtS / n;
  let q = state;
  for (let i = 0; i < n; i += 1) {
    // Evaluate road resistance from stage v_x independently at each RK4 stage.
    const k1 = derivative(q, control, vehicle, grip, mu, roadLoad, downforce);
    const k2 = derivative(plus(q, k1, h / 2), control, vehicle, grip, mu, roadLoad, downforce);
    const k3 = derivative(plus(q, k2, h / 2), control, vehicle, grip, mu, roadLoad, downforce);
    const k4 = derivative(plus(q, k3, h), control, vehicle, grip, mu, roadLoad, downforce);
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
