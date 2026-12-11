import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { simulateBaselineCaps } from "../src/sandboxSimulation.ts";
import { advancePowertrain } from "../src/sandboxPowertrain.ts";
import { trainDriver, validateCornerMemory } from "../src/driverTraining.ts";

function fixtureFor(track) {
  return JSON.parse(readFileSync(new URL(`../public/sandbox/${track}.json`, import.meta.url)));
}

const silverstone = fixtureFor("silverstone");
const formula = "red-bull-rb19-2023";
const aggressive = { gripUse: 0.8, brakingPreviewM: 77, steeringPreviewS: 1.06 };

async function simulate(fixture, id, driver, memory, line) {
  const cap = fixture.vehiclePresets[id].dynamicVehicle.maxSpeedMps;
  const [run] = await simulateBaselineCaps(fixture, [cap, cap], () => {}, undefined, undefined,
    undefined, true, undefined, id, [0, 0], 1, [driver], [memory], [line]);
  return run;
}

for (const track of ["circle-r50", "oval-100x60", "silverstone", "monaco-mapped"]) {
  test(`adaptive presets complete ${track} in both vehicle classes`, async () => {
    const fixture = fixtureFor(track);
    for (const id of ["mazda-mx5-2024-sport", formula]) {
      const run = await simulate(fixture, id);
      assert.equal(run.outcome, "lap_complete", id);
      assert.ok(run.lapTime > 0);
      assert.ok(run.frames.every(frame => frame.slice(0, 20).every(Number.isFinite)));
      if (track === "silverstone") {
        const reference = await simulate({ ...fixture, planner: "legacy" }, id);
        assert.notEqual(run.lapTime, reference.lapTime);
        assert.ok(run.frames.some(frame => frame[6] > 0.2));
      }
    }
  });
}

for (const [id, gears, power, topSpeed, loadAt200] of [
  ["toyota-gr86-6mt", 6, 172, 140 * 1.609344, 0],
  ["porsche-911-gt3-rs-992", 7, 386, 296, 409 * 9.80665],
]) {
  test(id + " uses its own gearbox, wheel loads and aero across exported tracks", async () => {
    const preset = silverstone.vehiclePresets[id];
    assert.equal(preset.powertrainConfig.gearRatios.length, gears);
    assert.equal(preset.peakPowerKw, power);
    assert.ok(Math.abs(preset.referenceTopSpeedMps * 3.6 - topSpeed) < 0.1);
    assert.ok(preset.dynamicVehicle.maxSpeedMps > preset.referenceTopSpeedMps);
    // Check the unconstrained engine / road-load equilibrium, independent of the planner.
    const road = preset.roadLoadConfig;
    const vehicle = preset.dynamicVehicle;
    let speed = 1;
    let state = { gear: 1 };
    for (let step = 0; step < 5000; step++) {
      const next = advancePowertrain(state, speed, vehicle.maxAccelerationMps2, vehicle,
        preset.powertrainConfig, preset.stockGearSetupId);
      state = next.state;
      const drag = 0.5 * road.airDensityKgM3 * road.dragCoefficient * road.frontalAreaM2 * speed ** 2;
      speed += 0.05 * (next.sample.availableAccelerationMps2 - drag / vehicle.massKg
        - road.gravityMps2 * road.rollingResistanceCoefficient);
    }
    assert.equal(state.gear, gears);
    assert.ok(Math.abs(speed * 3.6 - topSpeed) < 3, "equilibrium km/h " + speed * 3.6);
    for (const track of ["circle-r50", "oval-100x60", "silverstone", "monaco-mapped"]) {
      const fixture = fixtureFor(track);
      const run = await simulate(fixture, id);
      assert.equal(run.outcome, "lap_complete", track);
      assert.equal(run.carId, id);
      assert.equal(run.massKg, preset.dynamicVehicle.massKg);
      assert.equal(run.gearSetupId, preset.stockGearSetupId);
      assert.ok(run.frames.every(frame => frame.length === 22 && frame.every(Number.isFinite)));
      if (track !== "silverstone") continue;
      assert.ok(run.frames.some(frame => frame[20] >= 4));
      for (let i = 1; i < run.frames.length; i += 50) {
        const frame = run.frames[i];
        const wheelLoad = frame.slice(12, 16).reduce((sum, load) => sum + load, 0);
        assert.ok(Math.abs(wheelLoad - run.massKg * preset.gripConfig.gravityMps2 - frame[11]) < 2);
        // Interval forces use the previous forward speed. The recorded speed also
        // includes lateral motion, so test the aero reference on straights.
        const previous = run.frames[i - 1];
        if (Math.abs(frame[3] - previous[3]) < 0.001) {
          assert.ok(Math.abs(frame[11] - loadAt200 * (previous[4] * 3.6 / 200) ** 2) < 8);
        }
      }
    }
  });
}

test("aggressive RB19 brakes before the old Silverstone departure and completes the lap", async () => {
  const old = await simulate({ ...silverstone, planner: "legacy" }, formula, aggressive);
  const run = await simulate(silverstone, formula, aggressive);
  assert.equal(old.outcome, "off_track");
  assert.ok(Math.abs(old.incident.distanceM - 340.5) < 1);
  assert.ok(run.frames.some(frame => frame[7] < old.incident.distanceM && frame[6] > 0.2));
  assert.equal(run.outcome, "lap_complete");
});

test("adaptive Driver Lab searches three paths and the winner replays exactly", async () => {
  const car = silverstone.vehiclePresets[formula];
  const setup = { speedCapMps: car.dynamicVehicle.maxSpeedMps, setupId: "standard", grip: car.defaultGripMu,
    downforceAreaM2: car.downforceConfig.coefficientAreaM2, gearSetupId: car.stockGearSetupId, ballastKg: 0 };
  const settings = { gripUse: 0.4, brakingPreviewM: 65, steeringPreviewS: 0.95 };
  const result = await trainDriver(silverstone, formula, setup, settings, [], 3, () => {}, "line");
  assert.deepEqual(result.trials.map(trial => trial.effectiveLineStrategy), ["centreline", "wide-entry", "late-apex"]);
  assert.equal(result.best.lapTimeS, Math.min(...result.trials.filter(t => t.completedLap).map(t => t.lapTimeS)));
  const run = await simulate(silverstone, formula, settings, result.cornerMemory, result.best.lineStrategy);
  assert.deepEqual(run.frames, result.best.run.frames);
});

test("exploration selects a validated combination and replays its saved line and pace", async () => {
  const id = "toyota-gr86-6mt";
  const car = silverstone.vehiclePresets[id];
  const setup = { speedCapMps: car.dynamicVehicle.maxSpeedMps, setupId: "standard", grip: car.defaultGripMu,
    downforceAreaM2: car.downforceConfig.coefficientAreaM2, gearSetupId: car.stockGearSetupId, ballastKg: 0 };
  const settings = { gripUse: car.gripPlannerReserveFraction, brakingPreviewM: car.speedPlannerLookaheadM,
    steeringPreviewS: car.steeringLookaheadTimeS };
  const result = await trainDriver(silverstone, id, setup, settings, [], 8, () => {}, "explore");
  assert.equal(result.trials.length, 8);
  const clean = result.trials.filter(t => t.completedLap);
  assert.equal(result.best.lapTimeS, Math.min(...clean.map(t => t.lapTimeS)));
  assert.equal(result.best.lineStrategy, "adaptive");
  const memory = validateCornerMemory(JSON.parse(JSON.stringify(result.cornerMemory)));
  assert.ok(new Set(memory.map(m => m.lineStyle)).size > 1);
  const replay = await simulate(silverstone, id, settings, memory, result.best.lineStrategy);
  assert.deepEqual(replay.frames, result.best.run.frames);
  assert.throws(() => validateCornerMemory([{...memory[0], lineStyle: "adaptive"}]));
  assert.throws(() => validateCornerMemory([{...memory[0], lineStyle: "unknown"}]));
});
