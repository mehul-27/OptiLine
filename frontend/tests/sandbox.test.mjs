import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { limitCombinedTireForce, wheelGripCapacityN } from "../src/sandboxDynamics.ts";
import { simulateBaselineCaps } from "../src/sandboxSimulation.ts";
import { trainDriver } from "../src/driverTraining.ts";
import { deriveCornerWindows } from "../src/sandboxSimulation.ts";

const fixture = JSON.parse(
  readFileSync(new URL("../public/sandbox/silverstone.json", import.meta.url)),
);

// Historical comparisons exercise the exact controller used by the original snapshots.
fixture.planner = "legacy";

function close(actual, expected, tolerance, label) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${label}: ${actual} vs ${expected}`);
}

test("load-sensitive tyre capacity preserves the reference and penalizes higher wheel loads", () => {
  const grip = {
    schemaVersion: 1,
    gravityMps2: 9.80665,
    frontStaticLoadFraction: 0.5,
    loadSensitivityExponent: 0.107,
    referenceMassKg: 1000,
  };
  const referenceWheelLoadN = 0.5 * grip.referenceMassKg * grip.gravityMps2 / 2;
  const referenceCapacityN = wheelGripCapacityN(referenceWheelLoadN, grip, 0.9);
  close(referenceCapacityN, 0.9 * referenceWheelLoadN, 1e-9, "capacity at reference load");

  const evenLoads = [referenceWheelLoadN, referenceWheelLoadN, referenceWheelLoadN, referenceWheelLoadN];
  const unevenLoads = [1.6 * referenceWheelLoadN, 0.4 * referenceWheelLoadN, ...evenLoads.slice(2)];
  const capacity = (loads) => loads.reduce((sum, load, index) => (
    sum + wheelGripCapacityN(load, grip, 0.9)
  ), 0);
  assert.ok(capacity(unevenLoads) < capacity(evenLoads), "load transfer reduces total tyre force at fixed total load");

  const ballastedLoads = evenLoads.map((load) => load * 1.15);
  assert.ok(
    capacity(ballastedLoads) / 1150 < capacity(evenLoads) / 1000,
    "fixed stock tyre reference makes ballast reduce available force per vehicle kilogram",
  );
  assert.equal(wheelGripCapacityN(0, grip, 0.9), 0);
  assert.throws(
    () => wheelGripCapacityN(referenceWheelLoadN, { ...grip, referenceMassKg: undefined }, 0.9),
    /requires a fixed referenceMassKg/,
    "a positive load-sensitivity curve must not silently follow ballasted mass",
  );
});

test("combined tyre force remains within its load-sensitive friction-circle limit", () => {
  const limited = limitCombinedTireForce(800, 800, 1000);
  close(Math.hypot(limited.fxN, limited.fyN), 1000, 1e-9, "combined force magnitude");
  assert.equal(limited.utilization, 1);
  assert.ok(limited.fxN < 800 && limited.fyN < 800, "combined demand clips both axes");
  assert.deepEqual(limitCombinedTireForce(800, 800, 0), { fxN: 0, fyN: 0, utilization: 0 });
});

test("zero load sensitivity retains the linear μ times load limit", () => {
  const grip = {
    schemaVersion: 1,
    gravityMps2: 9.80665,
    frontStaticLoadFraction: 0.52,
    loadSensitivityExponent: 0,
    referenceMassKg: 1074,
  };
  for (const normalLoadN of [0, 100, 1000, 8000]) {
    close(wheelGripCapacityN(normalLoadN, grip, 0.9), 0.9 * normalLoadN, 1e-9, `${normalLoadN} N linear force limit`);
  }
});

function torqueAtRpm(curve, rpm) {
  if (rpm <= curve[0].rpm) return curve[0].torqueNm;
  if (rpm >= curve.at(-1).rpm) return curve.at(-1).torqueNm;
  for (let index = 0; index < curve.length - 1; index += 1) {
    const left = curve[index];
    const right = curve[index + 1];
    if (left.rpm <= rpm && rpm <= right.rpm) {
      const fraction = (rpm - left.rpm) / (right.rpm - left.rpm);
      return left.torqueNm + fraction * (right.torqueNm - left.torqueNm);
    }
  }
  throw new Error("Torque interpolation failed in parity test");
}

function assertReference(run, reference) {
  const cap = run.speedCapMps;
  assert.equal(run.outcome, reference.termination, `${cap} m/s outcome`);
  close(run.lapTime, reference.lapTimeS, 0.001, `${cap} m/s lap time`);
  assert.equal(run.frames.length - 1, reference.steps, `${cap} m/s step count`);
  for (const sample of reference.snapshots) {
    const [time, x, y, heading, speed, , , progress] = run.frames[sample.step];
    const label = `${cap} m/s, step ${sample.step}`;
    close(time, sample.elapsedS, 1e-9, `${label} clock`);
    close(x, sample.state.x, 0.01, `${label} x`);
    close(y, sample.state.y, 0.01, `${label} y`);
    close(heading, sample.state.heading, 0.0001, `${label} heading`);
    close(speed, sample.state.speed, 0.005, `${label} speed`);
    close(progress, sample.progressM, 0.01, `${label} progress`);
  }
  assert.equal(run.frames[0][5], 0);
  assert.equal(run.frames[0][6], 0);
  assert.ok(run.frames.every((frame) => frame[5] * frame[6] === 0));
}

function steadyThrottle(run) {
  const atCap = run.frames.find((frame) => frame[0] > 60 && frame[4] === run.speedCapMps);
  assert.ok(atCap, "controller settled at the speed cap");
  assert.equal(atCap[6], 0);
  return atCap[5];
}

test("Silverstone road-load runs match Python and use throttle at a steady cap", async () => {
  const [slow, fast] = await simulateBaselineCaps(fixture, [12, 32], () => {});
  const [middle, lowDrag] = await simulateBaselineCaps(fixture, [20, 32], () => {}, ["standard", "low_drag"]);
  const reference = fixture.golden.roadLoadBySetup;
  for (const run of [slow, middle, fast]) {
    assertReference(run, reference.standard[run.speedCapMps]);
  }
  assertReference(lowDrag, reference.low_drag[32]);

  const standard = fixture.setups.standard;
  const referenceLoad = (0.5 * standard.airDensityKgM3 * standard.dragCoefficient
    * standard.frontalAreaM2 * 12 ** 2) / standard.massKg
    + standard.rollingResistanceCoefficient * standard.gravityMps2;
  close(steadyThrottle(slow), referenceLoad / fixture.vehicle.maxAccelerationMps2, 0.001, "12 m/s holding throttle");
  assert.ok(steadyThrottle(fast) > steadyThrottle(lowDrag), "lower drag needs less throttle at the same speed");
});

test("Silverstone combined-grip runs match Python snapshots through lap completion", async () => {
  const comparisons = fixture.golden.dynamicGripByMu;
  assert.ok(comparisons, "Python exported combined-grip references");
  let observedHighGripBraking = false;
  for (const mu of [0.55, 1]) {
    const reference = comparisons[String(mu)];
    assert.ok(reference, `Python reference for μ=${mu}`);
    const [run] = await simulateBaselineCaps(
      fixture,
      [fixture.dynamicVehicle.maxSpeedMps, fixture.dynamicVehicle.maxSpeedMps],
      () => {},
      [reference.setupId, reference.setupId],
      [mu, mu],
    );

    assert.equal(run.gripMu, mu);
    assert.equal(run.outcome, reference.termination, `μ=${mu} outcome`);
    assert.equal(reference.termination, "lap_complete");
    close(run.lapTime, reference.lapTimeS, 0.001, `μ=${mu} lap time`);
    assert.equal(run.frames.length - 1, reference.steps, `μ=${mu} step count`);

    for (const sample of reference.snapshots) {
      const frame = run.frames[sample.step];
      assert.ok(frame, `μ=${mu}, step ${sample.step} replay frame exists`);
      const label = `μ=${mu}, step ${sample.step}`;
      close(frame[0], sample.elapsedS, 1e-9, `${label} clock`);
      close(frame[1], sample.state.x, 0.01, `${label} x`);
      close(frame[2], sample.state.y, 0.01, `${label} y`);
      close(frame[3], sample.state.heading, 0.0001, `${label} heading`);
      close(frame[4], sample.state.speed, 0.005, `${label} speed`);
      close(frame[5], Math.max(sample.normalizedAction[1], 0), 0.002, `${label} throttle`);
      close(frame[6], Math.max(-sample.normalizedAction[1], 0), 0.002, `${label} brake`);
      close(frame[7], sample.progressM, 0.01, `${label} progress`);
      close(
        frame[8],
        sample.tyreUtilization,
        0.000002,
        `${label} peak axle utilization`,
      );
    }

    const terminal = reference.snapshots.find((sample) => sample.termination !== null);
    assert.ok(terminal, `μ=${mu} has terminal outcome sample`);
    assert.equal(terminal.termination, reference.termination);
    assert.equal(terminal.crossing, "forward");
    assert.equal(run.frames.at(-1)[0], terminal.elapsedS);
    observedHighGripBraking ||= reference.snapshots.some((sample) => (
      sample.normalizedAction[1] <= -0.05
      && sample.normalizedAction[0] !== 0
      && sample.tyreUtilization >= 0.95
    ));
  }
  assert.ok(observedHighGripBraking, "at least one lap samples combined braking near the grip limit");
});

test("Silverstone downforce setups match Python laps and axle-load telemetry", async () => {
  const references = fixture.golden.dynamicGripBySetup;
  assert.ok(references, "Python exported downforce setup references");
  const areas = [0, 2.8];
  const [noDownforce, highDownforce] = await simulateBaselineCaps(
    fixture,
    [fixture.dynamicVehicle.maxSpeedMps, fixture.dynamicVehicle.maxSpeedMps],
    () => {},
    ["standard", "standard"],
    [0.7, 0.7],
    areas,
  );

  for (const [run, area, key] of [
    [noDownforce, areas[0], "area_0"],
    [highDownforce, areas[1], "area_2.8"],
  ]) {
    const reference = references[key];
    assert.ok(reference, `${key} Python reference`);
    assert.equal(run.gripMu, 0.7);
    assert.equal(run.downforceAreaM2, area);
    assert.equal(run.outcome, reference.termination, `${key} outcome`);
    assert.equal(reference.termination, "lap_complete");
    close(run.lapTime, reference.lapTimeS, 0.001, `${key} lap time`);
    assert.equal(run.frames.length - 1, reference.steps, `${key} step count`);

    for (const sample of reference.snapshots) {
      const frame = run.frames[sample.step];
      assert.ok(frame, `${key}, step ${sample.step} replay frame exists`);
      const label = `${key}, step ${sample.step}`;
      close(frame[0], sample.elapsedS, 1e-9, `${label} clock`);
      close(frame[1], sample.state.x, 0.01, `${label} x`);
      close(frame[2], sample.state.y, 0.01, `${label} y`);
      close(frame[3], sample.state.heading, 0.0001, `${label} heading`);
      close(frame[4], sample.state.speed, 0.005, `${label} speed`);
      close(frame[5], Math.max(sample.normalizedAction[1], 0), 0.002, `${label} throttle`);
      close(frame[6], Math.max(-sample.normalizedAction[1], 0), 0.002, `${label} brake`);
      close(frame[7], sample.progressM, 0.01, `${label} progress`);
      close(frame[8], sample.tyreUtilization, 0.000002, `${label} tyre utilization`);
      close(frame[9], sample.frontNormalLoadN, 1, `${label} front axle load`);
      close(frame[10], sample.rearNormalLoadN, 1, `${label} rear axle load`);
      close(frame[11], sample.downforceN, 0.05, `${label} aero downforce`);
    }

    const terminal = reference.snapshots.find((sample) => sample.termination !== null);
    assert.ok(terminal, `${key} has a terminal sample`);
    assert.equal(terminal.termination, "lap_complete");
    assert.equal(terminal.crossing, "forward");
    assert.equal(run.frames.at(-1)[0], terminal.elapsedS);
  }

  assert.equal(noDownforce.frames.at(-1)[11], 0);
  assert.ok(highDownforce.frames.some((frame) => frame[11] > 0));
});

test("Silverstone four-wheel runs match Python corner-load telemetry", async () => {
  const references = fixture.golden.doubleTrackBySetup;
  assert.ok(references, "Python exported four-wheel setup references");
  const areas = [0, 2.8];
  const [noDownforce, highDownforce] = await simulateBaselineCaps(
    fixture,
    [fixture.dynamicVehicle.maxSpeedMps, fixture.dynamicVehicle.maxSpeedMps],
    () => {},
    ["standard", "standard"],
    [0.7, 0.7],
    areas,
    true,
  );

  for (const [run, area, key] of [
    [noDownforce, areas[0], "area_0"],
    [highDownforce, areas[1], "area_2.8"],
  ]) {
    const reference = references[key];
    assert.ok(reference, `${key} Python four-wheel reference`);
    assert.equal(reference.mu, 0.7);
    assert.equal(reference.downforceCoefficientAreaM2, area);
    assert.equal(run.gripMu, 0.7);
    assert.equal(run.downforceAreaM2, area);
    assert.equal(run.fourWheel, true);
    assert.equal(run.outcome, "lap_complete", `${key} finishes the lap`);
    close(run.lapTime, reference.lapTimeS, 0.001, `${key} lap time`);
    assert.equal(run.frames.length - 1, reference.steps, `${key} step count`);

    for (const sample of reference.snapshots) {
      const frame = run.frames[sample.step];
      assert.ok(frame, `${key}, step ${sample.step} replay frame exists`);
      const label = `${key}, step ${sample.step}`;
      close(frame[0], sample.elapsedS, 1e-9, `${label} clock`);
      close(frame[1], sample.state.x, 0.01, `${label} x`);
      close(frame[2], sample.state.y, 0.01, `${label} y`);
      close(frame[3], sample.state.heading, 0.0001, `${label} heading`);
      close(frame[4], sample.state.speed, 0.005, `${label} speed`);
      close(frame[5], Math.max(sample.normalizedAction[1], 0), 0.002, `${label} throttle`);
      close(frame[6], Math.max(-sample.normalizedAction[1], 0), 0.002, `${label} brake`);
      close(frame[7], sample.progressM, 0.01, `${label} progress`);
      close(frame[8], Math.max(...sample.wheelUtilization), 0.000002, `${label} peak wheel utilization`);
      close(frame[9], sample.frontNormalLoadN, 1, `${label} front axle load`);
      close(frame[10], sample.rearNormalLoadN, 1, `${label} rear axle load`);
      close(frame[11], sample.downforceN, 0.05, `${label} downforce`);

      for (let wheel = 0; wheel < 4; wheel += 1) {
        close(frame[12 + wheel], sample.wheelNormalLoadsN[wheel], 1, `${label} wheel ${wheel} load`);
        close(frame[16 + wheel], sample.wheelUtilization[wheel], 0.000002, `${label} wheel ${wheel} utilization`);
      }
      close(
        frame[12] + frame[13],
        sample.frontNormalLoadN,
        1,
        `${label} front axle load conservation`,
      );
      close(
        frame[14] + frame[15],
        sample.rearNormalLoadN,
        1,
        `${label} rear axle load conservation`,
      );
    }
    const terminal = reference.snapshots.find((sample) => sample.termination !== null);
    assert.ok(terminal, `${key} has a terminal sample`);
    assert.equal(terminal.termination, "lap_complete");
    assert.equal(terminal.crossing, "forward");
  }
});

test("Silverstone automatic gearboxes match Python RPM and pedal traces", async () => {
  const references = fixture.golden.powertrainBySetup;
  assert.ok(references, "Python exported powertrain setup references");
  const setups = ["short", "long"];
  const [short, long] = await simulateBaselineCaps(
    fixture,
    [fixture.dynamicVehicle.maxSpeedMps, fixture.dynamicVehicle.maxSpeedMps],
    () => {},
    ["standard", "standard"],
    [0.7, 0.7],
    [2.8, 2.8],
    true,
    setups,
  );

  for (const [run, setup] of [[short, setups[0]], [long, setups[1]]]) {
    const reference = references[setup];
    assert.ok(reference, `${setup} Python gearbox reference`);
    assert.equal(reference.termination, "lap_complete");
    assert.equal(run.gearSetupId, setup);
    assert.equal(run.gripMu, 0.7);
    assert.equal(run.downforceAreaM2, 2.8);
    assert.equal(run.fourWheel, true);
    assert.equal(run.outcome, reference.termination, `${setup} outcome`);
    close(run.lapTime, reference.lapTimeS, 0.001, `${setup} lap time`);
    assert.equal(run.frames.length - 1, reference.steps, `${setup} step count`);

    for (const sample of reference.snapshots) {
      const frame = run.frames[sample.step];
      assert.ok(frame, `${setup}, step ${sample.step} frame exists`);
      const label = `${setup}, step ${sample.step}`;
      const powertrain = sample.powertrain;
      assert.ok(powertrain, `${label} has Python powertrain telemetry`);
      close(frame[0], sample.elapsedS, 1e-9, `${label} clock`);
      close(frame[1], sample.state.x, 0.01, `${label} x`);
      close(frame[2], sample.state.y, 0.01, `${label} y`);
      close(frame[3], sample.state.heading, 0.0001, `${label} heading`);
      close(frame[4], sample.state.speed, 0.005, `${label} speed`);
      close(frame[7], sample.progressM, 0.01, `${label} progress`);
      assert.equal(frame[20], powertrain.gear, `${label} engaged gear`);
      close(frame[21], powertrain.engineRpm, 0.1, `${label} engine RPM`);
      close(frame[5], powertrain.throttle, 0.002, `${label} delivered throttle`);
      close(
        frame[6],
        Math.max(-powertrain.deliveredAccelerationMps2 / fixture.dynamicVehicle.maxBrakingMps2, 0),
        0.002,
        `${label} brake command`,
      );
      const engineConfig = fixture.powertrainConfig;
      const torqueNm = torqueAtRpm(engineConfig.torqueCurve, powertrain.engineRpm);
      close(powertrain.engineTorqueNm, torqueNm, 1e-9, `${label} interpolated torque`);
      const availableAcceleration = Math.min(
        fixture.dynamicVehicle.maxAccelerationMps2,
        torqueNm
          * engineConfig.gearRatios[powertrain.gear - 1]
          * engineConfig.finalDriveBySetup[setup]
          * engineConfig.drivelineEfficiency
          / (engineConfig.wheelRadiusM * fixture.dynamicVehicle.massKg),
      );
      close(
        powertrain.availableAccelerationMps2,
        availableAcceleration,
        1e-9,
        `${label} available acceleration`,
      );
      const deliveredAcceleration = sample.action[1] > 0
        ? Math.min(sample.action[1], availableAcceleration)
        : sample.action[1];
      close(
        powertrain.deliveredAccelerationMps2,
        deliveredAcceleration,
        1e-9,
        `${label} delivered acceleration`,
      );
      close(
        powertrain.throttle,
        deliveredAcceleration > 0 ? deliveredAcceleration / availableAcceleration : 0,
        1e-9,
        `${label} calculated throttle`,
      );
      close(
        powertrain.deliveredAccelerationMps2,
        sample.powertrain.deliveredAccelerationMps2,
        1e-12,
        `${label} delivered acceleration reference`,
      );
    }

    const terminal = reference.snapshots.find((sample) => sample.termination !== null);
    assert.ok(terminal, `${setup} has terminal sample`);
    assert.equal(terminal.termination, "lap_complete");
    assert.equal(terminal.crossing, "forward");
    const gearChanges = run.frames.slice(1).filter((frame, index) => (
      frame[20] !== run.frames[index][20]
    ));
    assert.equal(gearChanges.length, reference.gearShiftCount, `${setup} shift count`);
    assert.ok(gearChanges.length > 0, `${setup} exercises automatic shifting`);
    for (const event of reference.gearShifts) {
      const frame = run.frames[event.step];
      assert.ok(frame, `${setup} shift event at step ${event.step} has a replay frame`);
      assert.equal(frame[20], event.gear, `${setup} gear at shift step ${event.step}`);
      close(frame[21], event.engineRpm, 0.1, `${setup} RPM at shift step ${event.step}`);
    }
    let interpolated80KphTime = null;
    for (let index = 1; index < run.frames.length; index += 1) {
      const beforeSpeed = run.frames[index - 1][4];
      const afterSpeed = run.frames[index][4];
      if (beforeSpeed < 80 / 3.6 && afterSpeed >= 80 / 3.6) {
        const fraction = (80 / 3.6 - beforeSpeed) / (afterSpeed - beforeSpeed);
        interpolated80KphTime = (index - 1 + fraction) * fixture.dtS;
        break;
      }
    }
    assert.notEqual(interpolated80KphTime, null, `${setup} reaches 80 km/h`);
    close(reference.timeTo80KphS, interpolated80KphTime, 0.002, `${setup} first 80 km/h time`);
  }
});

test("Miata vehicle-limit laps are uncapped by the old 32 m/s preset", async () => {
  const carId = "mazda-mx5-2024-sport";
  const preset = fixture.vehiclePresets[carId];
  const references = fixture.golden.mazdaPerformanceByBallast;
  assert.ok(references, "Python exported vehicle-limit references");
  assert.equal(preset.dynamicVehicle.maxSpeedMps, 65);
  assert.ok(preset.referenceTopSpeedMps > 60 && preset.referenceTopSpeedMps < 62);
  const straightLineSpeed = references.stock.straightLineTopSpeedMps;
  close(straightLineSpeed, preset.referenceTopSpeedMps, 0.25, "calibrated straight-line speed");
  assert.ok(references.stock.peakOneSecondCgLateralAccelMps2 > 0.85 * preset.gripConfig.gravityMps2);
  assert.ok(references.stock.peakOneSecondCgLateralAccelMps2 < 0.93 * preset.gripConfig.gravityMps2);
  const runs = await simulateBaselineCaps(
    fixture, [65, 65], () => {}, ["standard", "standard"],
    [preset.defaultGripMu, preset.defaultGripMu], [0, 0], true,
    undefined, carId, [0, 75],
  );
  for (const [index, run] of runs.entries()) {
    const reference = references[index === 0 ? "stock" : "ballast_75kg"];
    const ballast = index * 75;
    assert.equal(run.outcome, "lap_complete", `${ballast} kg outcome`);
    assertReference(run, reference);
    close(run.lapTime, reference.lapTimeS, 0.001, `${ballast} kg lap time`);
    assert.equal(run.frames.length - 1, reference.steps, `${ballast} kg steps`);
    const peakSpeed = Math.max(...run.frames.map((frame) => frame[4]));
    close(peakSpeed, reference.peakSpeedMps, 0.005, `${ballast} kg track peak speed`);
    assert.ok(peakSpeed > 32, `${ballast} kg exceeds the previous 32 m/s ceiling`);
    assert.ok(peakSpeed < preset.referenceTopSpeedMps, `${ballast} kg track corners keep lap peak below straight-line top speed`);
    assert.equal(run.massKg, preset.dynamicVehicle.massKg + ballast);
    let timeTo80 = null;
    for (let frameIndex = 1; frameIndex < run.frames.length; frameIndex += 1) {
      const before = run.frames[frameIndex - 1];
      const after = run.frames[frameIndex];
      if (before[4] < 80 / 3.6 && after[4] >= 80 / 3.6) {
        const fraction = (80 / 3.6 - before[4]) / (after[4] - before[4]);
        timeTo80 = before[0] + fraction * (after[0] - before[0]);
        break;
      }
    }
    close(timeTo80, reference.timeTo80KphS, 0.002, `${ballast} kg time to 80 km/h`);
    assert.equal(run.frames.slice(1).filter((frame, frameIndex) => frame[20] !== run.frames[frameIndex][20]).length,
      reference.gearShiftCount, `${ballast} kg gear changes`);
    for (const sample of reference.snapshots) {
      const frame = run.frames[sample.step];
      const label = `${ballast} kg, step ${sample.step}`;
      close(frame[1], sample.state.x, 0.01, `${label} x`);
      close(frame[2], sample.state.y, 0.01, `${label} y`);
      close(frame[4], sample.state.speed, 0.005, `${label} speed`);
      for (const [wheel, expected] of sample.wheelNormalLoadsN.entries()) {
        close(frame[12 + wheel], expected, 0.5, `${label} wheel ${wheel} load`);
        close(frame[16 + wheel], sample.wheelUtilization[wheel], 0.002, `${label} wheel ${wheel} grip`);
      }
      assert.equal(frame[20], sample.powertrain.gear, `${label} gear`);
      close(frame[21], sample.powertrain.engineRpm, 0.1, `${label} RPM`);
    }
  }
});

test("RB19 estimated four-wheel run matches Python snapshots with its race gearbox", async () => {
  const carId = "red-bull-rb19-2023";
  const preset = fixture.vehiclePresets[carId];
  const reference = fixture.golden.rb19Performance;
  assert.ok(preset, "Python exported the RB19 named preset");
  assert.ok(reference, "Python exported RB19 Silverstone parity references");
  assert.equal(preset.stockGearSetupId, "race");
  assert.equal(preset.powertrainConfig.gearRatios.length, 8);
  assert.equal(preset.dynamicVehicle.massKg, 798);
  assert.equal(reference.termination, "lap_complete");

  const [run] = await simulateBaselineCaps(
    fixture, [preset.dynamicVehicle.maxSpeedMps, preset.dynamicVehicle.maxSpeedMps], () => {},
    ["standard", "standard"], [preset.defaultGripMu, preset.defaultGripMu],
    [preset.downforceConfig.coefficientAreaM2, preset.downforceConfig.coefficientAreaM2],
    true, undefined, carId, [0, 0], 1,
  );
  assert.equal(run.outcome, reference.termination);
  assert.equal(run.gearSetupId, "race");
  assert.equal(run.carId, carId);
  assert.equal(run.massKg, 798);
  assert.equal(run.frames.length - 1, reference.steps);
  close(run.lapTime, reference.lapTimeS, 0.001, "RB19 estimated-model lap time");
  close(Math.max(...run.frames.map((frame) => frame[4])), reference.peakSpeedMps, 0.005, "RB19 peak Silverstone speed");

  for (const sample of reference.snapshots) {
    const frame = run.frames[sample.step];
    const label = `RB19 step ${sample.step}`;
    assert.ok(frame, `${label} frame exists`);
    close(frame[0], sample.elapsedS, 1e-9, `${label} clock`);
    close(frame[1], sample.state.x, 0.01, `${label} x`);
    close(frame[2], sample.state.y, 0.01, `${label} y`);
    close(frame[3], sample.state.heading, 0.0001, `${label} heading`);
    close(frame[4], sample.state.speed, 0.005, `${label} speed`);
    close(frame[7], sample.progressM, 0.01, `${label} progress`);
    close(frame[8], sample.tyreUtilization, 0.000002, `${label} tyre utilization`);
    close(frame[11], sample.downforceN, 0.05, `${label} downforce`);
    for (let wheel = 0; wheel < 4; wheel += 1) {
      close(frame[12 + wheel], sample.wheelNormalLoadsN[wheel], 1, `${label} wheel ${wheel} load`);
      close(frame[16 + wheel], sample.wheelUtilization[wheel], 0.000002, `${label} wheel ${wheel} utilization`);
    }
    assert.equal(frame[20], sample.powertrain.gear, `${label} gear`);
    close(frame[21], sample.powertrain.engineRpm, 0.1, `${label} engine RPM`);
  }
});

test("Driver Lab keeps locked settings and ranks complete laps ahead of off-track attempts", async () => {
  const carId = "red-bull-rb19-2023";
  const preset = fixture.vehiclePresets[carId];
  const settings = {
    gripUse: preset.gripPlannerReserveFraction,
    brakingPreviewM: preset.speedPlannerLookaheadM,
    steeringPreviewS: preset.steeringLookaheadTimeS,
  };
  const setup = {
    speedCapMps: preset.dynamicVehicle.maxSpeedMps,
    setupId: "standard",
    grip: preset.defaultGripMu,
    downforceAreaM2: preset.downforceConfig.coefficientAreaM2,
    gearSetupId: preset.stockGearSetupId,
    ballastKg: 0,
  };
  const progress = [];
  const { baseline, best, trials } = await trainDriver(
    fixture, carId, setup, settings, ["gripUse", "brakingPreviewM"], 8,
    ({ completed }) => progress.push(completed),
  );

  assert.equal(trials.length, 8);
  assert.deepEqual(progress, [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.ok(trials.every((trial) => trial.settings.steeringPreviewS === settings.steeringPreviewS));
  assert.ok(trials.some((trial) => trial.outcome === "off_track"));
  assert.equal(best.lapTimeS, Math.min(...trials.filter((trial) => trial.completedLap).map((trial) => trial.lapTimeS)));
  assert.equal(best.run.outcome, "lap_complete");
  assert.equal(best.run.massKg, baseline.run.massKg);
  assert.ok(best.lapTimeS < baseline.lapTimeS);
  close(baseline.lapTimeS, fixture.golden.rb19Performance.lapTimeS, 1e-6, "reference driver");

  const [, retest] = await simulateBaselineCaps(
    fixture, [setup.speedCapMps, setup.speedCapMps], () => {}, undefined, undefined, undefined,
    true, undefined, carId, undefined, 2, [settings, best.settings],
  );
  assert.equal(retest.lapTime, best.run.lapTime);
});

test("corner learning pauses a failed turn, explores a fresh turn, and preserves exact replay memory", async () => {
  const carId = "red-bull-rb19-2023";
  const preset = fixture.vehiclePresets[carId];
  const settings = {
    gripUse: preset.gripPlannerReserveFraction,
    brakingPreviewM: preset.speedPlannerLookaheadM,
    steeringPreviewS: preset.steeringLookaheadTimeS,
  };
  const setup = {
    speedCapMps: preset.dynamicVehicle.maxSpeedMps,
    setupId: "standard",
    grip: preset.defaultGripMu,
    downforceAreaM2: preset.downforceConfig.coefficientAreaM2,
    gearSetupId: preset.stockGearSetupId,
    ballastKg: 0,
  };
  const corners = deriveCornerWindows(fixture.baselinePath.samples, fixture.baselinePath.samples.at(-1).s);
  const riskyTurn = corners.find((corner) => corner.cornerId === "turn-5410");
  assert.ok(riskyTurn, "fixture has the final high-speed corner");
  const memory = [{ ...riskyTurn, speedScale: 1.12, saturated: true }];
  const progress = [];
  const trained = await trainDriver(
    fixture, carId, setup, settings, [], 4,
    (event) => progress.push(event),
    "learn", memory,
  );

  assert.equal(trained.trials.length, 4);
  assert.equal(trained.trials[0].outcome, "off_track");
  assert.equal(trained.trials[0].incident.cornerId, riskyTurn.cornerId);
  assert.equal(trained.trials[0].incident.targetSpeedKmh > 0, true);
  assert.equal(trained.trials[0].incident.steeringPct >= 0, true);
  assert.equal(trained.trials[0].learningEvent.kind, "target_reduced");
  assert.equal(trained.trials[0].learnedCornerMemory[0].speedScale, 1.04);
  assert.equal(trained.trials[0].learnedCornerMemory[0].paused, true);
  assert.equal(trained.trials[2].outcome, "lap_complete");
  assert.ok(trained.trials[2].learningEvent.cornerId !== riskyTurn.cornerId);
  assert.equal(trained.trials[2].cornerMemory.find((item) => item.cornerId === riskyTurn.cornerId).speedScale, 0.96);
  assert.equal(trained.trials[2].learnedCornerMemory.find((item) => item.cornerId === riskyTurn.cornerId).speedScale, 0.96);
  assert.ok(trained.trials[2].learnedCornerMemory.some((item) => item.cornerId !== riskyTurn.cornerId && item.speedScale === 1.03));
  assert.ok(progress.every((event) => event.trial.settings.steeringPreviewS === settings.steeringPreviewS));
  assert.equal(trained.best.run.outcome, "lap_complete");

  const [, replay] = await simulateBaselineCaps(
    fixture, [setup.speedCapMps, setup.speedCapMps], () => {}, undefined, undefined, undefined,
    true, undefined, carId, undefined, 2,
    [settings, trained.best.settings],
    [memory, trained.cornerMemory],
  );
  assert.equal(replay.lapTime, trained.best.run.lapTime);
});

test("line search drives different paths and can replay its chosen line", async () => {
  const carId = "red-bull-rb19-2023";
  const preset = fixture.vehiclePresets[carId];
  const cap = preset.dynamicVehicle.maxSpeedMps;
  const settings = { gripUse: 0.4, brakingPreviewM: 65, steeringPreviewS: 0.95 };
  const setup = {
    speedCapMps: cap, setupId: "standard", grip: preset.defaultGripMu,
    downforceAreaM2: preset.downforceConfig.coefficientAreaM2, gearSetupId: preset.stockGearSetupId, ballastKg: 0,
  };
  const result = await trainDriver(fixture, carId, setup, settings, [], 3, () => {}, "line");
  assert.deepEqual(result.trials.map((trial) => trial.effectiveLineStrategy), ["centreline", "wide-entry", "late-apex"]);
  assert.ok(result.trials.every((trial) => trial.completedLap));
  assert.equal(result.best.lapTimeS, Math.min(...result.trials.map((trial) => trial.lapTimeS)));
  assert.ok(result.best.lapTimeS < result.baseline.lapTimeS);

  const [replay] = await simulateBaselineCaps(
    fixture, [cap, cap], () => {}, undefined, undefined, undefined, true, undefined, carId, undefined,
    1, [settings], [result.cornerMemory], [result.best.lineStrategy],
  );
  assert.equal(replay.lineStrategy, result.best.lineStrategy);
  assert.deepEqual(replay.frames, result.best.run.frames);
});

test("the original 32 m/s Miata comparison remains reproducible", async () => {
  const carId = "mazda-mx5-2024-sport";
  const legacyFixture = structuredClone(fixture);
  const preset = legacyFixture.vehiclePresets[carId];
  preset.dynamicVehicle.maxBrakingMps2 = 6;
  preset.gripConfig.mu = 0.7;
  preset.gripConfig.loadSensitivityExponent = 0;
  preset.defaultGripMu = 0.7;
  preset.gripPlannerReserveFraction = 0.35;
  preset.speedPlannerLookaheadM = 20;
  preset.roadLoadConfig.dragCoefficient = 0.34;
  preset.roadLoadConfig.frontalAreaM2 = 1.82;
  const runs = await simulateBaselineCaps(
    legacyFixture, [32, 32], () => {}, ["standard", "standard"],
    [0.7, 0.7], [0, 0], true, undefined, carId, [0, 75],
  );
  const references = Object.values(fixture.golden.mazdaByBallast);
  for (const [index, run] of runs.entries()) {
    const ballast = index * 75;
    const reference = references.find((entry) => entry.ballastKg === ballast);
    assert.ok(reference, `reference with ${ballast} kg ballast`);
    assert.equal(run.outcome, "lap_complete");
    assertReference(run, reference);
  }
});

test("legacy fixtures retain the zero-road-load benchmark", async () => {
  const { setups, ...legacyFixture } = fixture;
  const [slow, fast] = await simulateBaselineCaps(legacyFixture, [12, 32], () => {});
  for (const run of [slow, fast]) {
    assertReference(run, fixture.golden.baselineByCap[run.speedCapMps]);
    assert.equal(steadyThrottle(run), 0);
  }
});

test("a single-run request simulates only the first setup", async () => {
  const reported = [];
  const runs = await simulateBaselineCaps({ ...fixture, maxSteps: 1 }, [12, 32],
    ({ index }) => reported.push(index), undefined, undefined, undefined, false, undefined, undefined, undefined, 1);
  assert.equal(runs.length, 1);
  assert.equal(runs[0].speedCapMps, 12);
  assert.ok(reported.length > 0);
  assert.ok(reported.every((index) => index === 0));
});

test("episode limit produces a timeout without a lap time", async () => {
  const [first, second] = await simulateBaselineCaps({ ...fixture, maxSteps: 1 }, [12, 32], () => {});
  for (const run of [first, second]) {
    assert.equal(run.outcome, "time_limit");
    assert.equal(run.lapTime, null);
    assert.equal(run.frames.length, 2);
  }
});

test("a rear-axle step across the outside edge ends the run", async () => {
  const [outer, inner] = fixture.track.gate.line;
  const outwardHeading = Math.atan2(outer[1] - inner[1], outer[0] - inner[0]);
  const trial = {
    ...fixture,
    initialState: {
      x: outer[0] + (inner[0] - outer[0]) * 0.01,
      y: outer[1] + (inner[1] - outer[1]) * 0.01,
      heading: outwardHeading,
      speed: 6,
    },
  };
  const [run] = await simulateBaselineCaps(trial, [12, 12], () => {});
  assert.equal(run.outcome, "off_track");
  assert.equal(run.lapTime, null);
  assert.equal(run.frames.at(-1)[0], 0.1);
});
