import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { simulateBaselineCaps } from "../src/sandboxSimulation.ts";
import { trainDriver } from "../src/driverTraining.ts";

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

test("aggressive RB19 brakes before the old Silverstone departure and completes the lap", async () => {
  const old = await simulate({ ...silverstone, planner: "legacy" }, formula, aggressive);
  const run = await simulate(silverstone, formula, aggressive);
  assert.equal(old.outcome, "off_track");
  assert.ok(Math.abs(old.incident.distanceM - 340.5) < 1);
  assert.ok(run.frames.some(frame => frame[7] < old.incident.distanceM && frame[6] > 0.2));
  assert.equal(run.outcome, "lap_complete");
});

test("adaptive Driver Lab searches all three paths and the winner replays exactly", async () => {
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
