import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { buildWheelSpeedProfile } from "../src/wheelPlanner.ts";

const fixture = JSON.parse(readFileSync(new URL("../public/sandbox/silverstone.json", import.meta.url)));
const miata = fixture.vehiclePresets["mazda-mx5-2024-sport"];
const rb19 = fixture.vehiclePresets["red-bull-rb19-2023"];

function circleSamples(radiusM, count = 120) {
  const length = 2 * Math.PI * radiusM;
  const samples = Array.from({ length: count + 1 }, (_, index) => {
    const angle = index * 2 * Math.PI / count;
    return { s: length * index / count, x: radiusM * Math.cos(angle), y: radiusM * Math.sin(angle), curvature: 1 / radiusM };
  });
  samples[count].curvature = samples[0].curvature;
  return samples;
}

function options(car, samples, reserveFraction = 0.6) {
  return {
    samples,
    speedCapMps: car.dynamicVehicle.maxSpeedMps,
    vehicle: car.dynamicVehicle,
    grip: car.gripConfig,
    mu: car.defaultGripMu,
    doubleTrack: { ...car.doubleTrackConfig, driveForceRearFraction: car.driveForceRearFraction },
    downforce: car.downforceConfig,
    reserveFraction,
  };
}

test("four-wheel envelope is finite, cyclic, and responds to both car classes", () => {
  const samples = circleSamples(50);
  for (const car of [miata, rb19]) {
    const profile = buildWheelSpeedProfile(options(car, samples));
    assert.equal(profile.length, samples.length);
    assert.ok(profile.every(value => Number.isFinite(value) && value >= 0));
    assert.equal(profile[0], profile.at(-1));
    assert.ok(Math.max(...profile) < car.dynamicVehicle.maxSpeedMps);
  }
  const roadCarSpeed = Math.max(...buildWheelSpeedProfile(options(miata, samples)));
  const formulaSpeed = Math.max(...buildWheelSpeedProfile(options(rb19, samples)));
  assert.notEqual(Math.round(roadCarSpeed * 10), Math.round(formulaSpeed * 10));
});

test("driver reserve changes planned corner speed", () => {
  const samples = circleSamples(50);
  const cautious = buildWheelSpeedProfile(options(rb19, samples, 0.4));
  const ambitious = buildWheelSpeedProfile(options(rb19, samples, 0.8));
  assert.ok(Math.max(...ambitious) > Math.max(...cautious) * 1.2);
});

test("limited braking causes earlier speed reduction before a corner", () => {
  const count = 120;
  const samples = Array.from({ length: count + 1 }, (_, index) => ({
    s: index * 10,
    x: index * 10,
    y: 0,
    curvature: index >= 60 && index <= 64 ? 0.01 : 0,
  }));
  samples[count].curvature = samples[0].curvature;
  const normalCar = structuredClone(miata);
  const weakBrakes = structuredClone(miata);
  weakBrakes.dynamicVehicle.maxBrakingMps2 = 3;
  const normal = buildWheelSpeedProfile(options(normalCar, samples, 0.8));
  const weak = buildWheelSpeedProfile(options(weakBrakes, samples, 0.8));
  assert.ok(normal[50] < normalCar.dynamicVehicle.maxSpeedMps);
  assert.ok(weak[50] < normal[50]);
  assert.ok(weak[62] <= normal[62] + 1e-8);
});

test("inside-wheel loading limits high targets in either direction and local caution still applies", () => {
  const samples = circleSamples(50);
  const config = options(rb19, samples, 0.8);
  const loaded = buildWheelSpeedProfile(config);
  const level = buildWheelSpeedProfile({ ...config, grip: { ...config.grip, centerOfGravityHeightM: 0 } });
  assert.ok(loaded[0] < level[0]);
  const mirrored = samples.map(sample => ({ ...sample, curvature: -sample.curvature }));
  assert.deepEqual(buildWheelSpeedProfile({ ...config, samples: mirrored }), loaded);
  const learned = buildWheelSpeedProfile({ ...config, localSpeedScale: s => s < 10 ? 0.92 : 1 });
  assert.ok(Math.abs(learned[0] / loaded[0] - 0.92) < 1e-6);
  assert.equal(learned[0], learned.at(-1));
});

test("the forward pass respects engine and driven-wheel limits on a straight", () => {
  const samples = circleSamples(100);
  for (const sample of samples) if (sample.s > 50 && sample.s < 600) sample.curvature = 0;
  const config = options(miata, samples);
  const normal = buildWheelSpeedProfile(config);
  const slow = buildWheelSpeedProfile({ ...config, availableAcceleration: () => 1 });
  assert.ok(slow[22] < normal[22]);
  const awd = buildWheelSpeedProfile({ ...config, doubleTrack: { ...config.doubleTrack, driveForceRearFraction: 0.5 } });
  assert.ok(awd[22] > normal[22]);
});
