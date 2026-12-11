/** Vehicle-specific gearing preset name (for example `stock`, `race`, `short`). */
export type GearSetupId = string;

export interface PowertrainConfig {
  schemaVersion: 1;
  wheelRadiusM: number;
  drivelineEfficiency: number;
  idleRpm: number;
  shiftUpRpm: number;
  shiftDownRpm: number;
  driveForceRearFraction?: number;
  torqueCurve: { rpm: number; torqueNm: number }[];
  gearRatios: number[];
  finalDriveBySetup: Record<string, number>;
}

export interface PowertrainState {
  gear: number;
}

export interface PowertrainSample {
  gear: number;
  engineRpm: number;
  engineTorqueNm: number;
  throttle: number;
  availableAccelerationMps2: number;
  deliveredAccelerationMps2: number;
  shifted: boolean;
}

export interface PowertrainVehicle {
  massKg: number;
  maxAccelerationMps2: number;
}

function engineRpm(speedMps: number, gear: number, config: PowertrainConfig, finalDriveRatio: number): number {
  const wheelRadPerSec = speedMps / config.wheelRadiusM;
  const crankRadPerSec = wheelRadPerSec * config.gearRatios[gear - 1] * finalDriveRatio;
  return Math.max(config.idleRpm, crankRadPerSec * 60 / (2 * Math.PI));
}

function torqueAtRpm(rpm: number, curve: PowertrainConfig["torqueCurve"]): number {
  if (rpm <= curve[0].rpm) return curve[0].torqueNm;
  if (rpm >= curve[curve.length - 1].rpm) return curve[curve.length - 1].torqueNm;
  for (let index = 0; index < curve.length - 1; index += 1) {
    const left = curve[index];
    const right = curve[index + 1];
    if (left.rpm <= rpm && rpm <= right.rpm) {
      const fraction = (rpm - left.rpm) / (right.rpm - left.rpm);
      return left.torqueNm + fraction * (right.torqueNm - left.torqueNm);
    }
  }
  throw new Error("Powertrain torque interpolation failed");
}

export function advancePowertrain(
  state: PowertrainState,
  speedMps: number,
  requestedAccelerationMps2: number,
  vehicle: PowertrainVehicle,
  config: PowertrainConfig,
  setupId: GearSetupId,
): { state: PowertrainState; sample: PowertrainSample } {
  const finalDriveRatio = config.finalDriveBySetup[setupId];
  let gear = state.gear;
  let shifted = false;
  const currentRpm = engineRpm(speedMps, gear, config, finalDriveRatio);
  if (currentRpm >= config.shiftUpRpm && gear < config.gearRatios.length) {
    const candidateRpm = engineRpm(speedMps, gear + 1, config, finalDriveRatio);
    if (candidateRpm >= config.shiftDownRpm) {
      gear += 1;
      shifted = true;
    }
  } else if (currentRpm <= config.shiftDownRpm && gear > 1) {
    const candidateRpm = engineRpm(speedMps, gear - 1, config, finalDriveRatio);
    if (candidateRpm <= config.shiftUpRpm) {
      gear -= 1;
      shifted = true;
    }
  }

  const rpm = engineRpm(speedMps, gear, config, finalDriveRatio);
  const torqueNm = torqueAtRpm(rpm, config.torqueCurve);
  const available = Math.min(
    vehicle.maxAccelerationMps2,
    torqueNm * config.gearRatios[gear - 1] * finalDriveRatio * config.drivelineEfficiency
      / (config.wheelRadiusM * vehicle.massKg),
  );
  const delivered = requestedAccelerationMps2 > 0
    ? Math.min(requestedAccelerationMps2, available)
    : requestedAccelerationMps2;
  const throttle = requestedAccelerationMps2 > 0 && available > 0 ? delivered / available : 0;
  return {
    state: { gear },
    sample: {
      gear,
      engineRpm: rpm,
      engineTorqueNm: torqueNm,
      throttle,
      availableAccelerationMps2: available,
      deliveredAccelerationMps2: delivered,
      shifted,
    },
  };
}

export function validatePowertrainConfig(value: PowertrainConfig): void {
  if (!value || value.schemaVersion !== 1) throw new Error("Powertrain simulation requires powertrainConfig schemaVersion 1");
  const positive = [value.wheelRadiusM, value.drivelineEfficiency, value.idleRpm, value.shiftUpRpm, value.shiftDownRpm];
  if (positive.some((entry) => !Number.isFinite(entry) || entry <= 0)
    || value.drivelineEfficiency > 1
    || (value.driveForceRearFraction !== undefined
      && (!Number.isFinite(value.driveForceRearFraction) || value.driveForceRearFraction < 0 || value.driveForceRearFraction > 1))
    || value.shiftDownRpm >= value.shiftUpRpm
    || value.torqueCurve.length < 2
    || value.gearRatios.length < 1
    || value.torqueCurve.some((point, index) => !Number.isFinite(point.rpm) || point.rpm <= 0
      || !Number.isFinite(point.torqueNm) || point.torqueNm <= 0
      || (index > 0 && point.rpm <= value.torqueCurve[index - 1].rpm))
    || value.gearRatios.some((ratio, index) => !Number.isFinite(ratio) || ratio <= 0
      || (index > 0 && ratio >= value.gearRatios[index - 1]))) {
    throw new Error("Powertrain configuration contains invalid values");
  }
  const finalDriveEntries = Object.entries(value.finalDriveBySetup ?? {});
  if (finalDriveEntries.length === 0 || finalDriveEntries.some(([setup, ratio]) => (
    !setup || !Number.isFinite(ratio) || ratio <= 0
  ))) throw new Error("Powertrain configuration must contain named positive final drive ratios");
}
