import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { simulateBaselineCaps } from "../src/sandboxSimulation.ts";

const fixture = JSON.parse(
  readFileSync(new URL("../public/sandbox/silverstone.json", import.meta.url)),
);

function close(actual, expected, tolerance, label) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${label}: ${actual} vs ${expected}`);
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

test("legacy fixtures retain the zero-road-load benchmark", async () => {
  const { setups, ...legacyFixture } = fixture;
  const [slow, fast] = await simulateBaselineCaps(legacyFixture, [12, 32], () => {});
  for (const run of [slow, fast]) {
    assertReference(run, fixture.golden.baselineByCap[run.speedCapMps]);
    assert.equal(steadyThrottle(run), 0);
  }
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
