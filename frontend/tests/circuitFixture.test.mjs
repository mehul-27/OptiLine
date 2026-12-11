import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { buildCircuitFixture } from "../src/circuitFixture.ts";
import { simulateBaselineCaps } from "../src/sandboxSimulation.ts";

const silverstone = JSON.parse(readFileSync(new URL("../public/sandbox/silverstone.json", import.meta.url)));

function circle(radiusM = 50, count = 160, clockwise = false) {
  return Array.from({ length: count }, (_, index) => {
    const sign = clockwise ? -1 : 1;
    const angle = sign * index * 2 * Math.PI / count;
    return [radiusM * Math.cos(angle), radiusM * Math.sin(angle)];
  });
}

for (const clockwise of [false, true]) {
  test(`generated circuit boundaries retain paired cross sections (clockwise=${clockwise})`, () => {
    const fixture = buildCircuitFixture({ points: circle(100, 160, clockwise) }, silverstone, {
      trackId: "test-r50", halfWidthM: 6, sampleSpacingM: 5,
    });
    const samples = fixture.centerline.points;
    const { outer, inner, gate } = fixture.track;
    assert.equal(outer.length, samples.length);
    assert.equal(inner.length, samples.length);
    assert.equal(fixture.centerline.curvature.length, samples.length);
    assert.equal(fixture.baselinePath.samples.length, samples.length + 1);
    assert.ok(Math.abs(fixture.baselinePath.samples.at(-1).s - (fixture.baselinePath.samples.at(-2).s +
      Math.hypot(samples[0][0] - samples.at(-1)[0], samples[0][1] - samples.at(-1)[1]))) < 0.01);
    for (let i = 0; i < samples.length; i += 1) {
      const pairedOuter = outer[(samples.length - i) % samples.length];
      const pairedInner = inner[i];
      assert.ok(Math.hypot(
        (pairedOuter[0] + pairedInner[0]) / 2 - samples[i][0],
        (pairedOuter[1] + pairedInner[1]) / 2 - samples[i][1],
      ) < 0.01, `cross section ${i} stays centred on the racing reference`);
    }
    assert.equal(fixture.track.halfWidthM, 6);
    assert.equal(fixture.trackId, "test-r50");
    assert.ok(Math.abs(Math.hypot(gate.line[0][0] - gate.line[1][0], gate.line[0][1] - gate.line[1][1]) - 12) < 0.01);
    assert.ok(Math.abs(Math.hypot(...gate.forward) - 1) < 1e-10);
    assert.ok(Math.abs(Math.abs(fixture.centerline.curvature[10]) - 1 / 100) < 0.001);
    assert.equal(fixture.vehiclePresets, silverstone.vehiclePresets);
    assert.ok(fixture.maxSteps > 0 && fixture.maxSteps < silverstone.maxSteps);
  });
}

test("fixture converter rejects malformed or implausibly short circuit data", () => {
  assert.throws(() => buildCircuitFixture({ points: [[0, 0], [1, 1]] }, silverstone, { trackId: "bad" }), /at least eight/);
  assert.throws(() => buildCircuitFixture({ points: circle().map((p, i) => i === 4 ? [NaN, p[1]] : p) }, silverstone, { trackId: "bad" }), /finite/);
  assert.throws(() => buildCircuitFixture({ points: circle(20) }, silverstone, { trackId: "too-short" }), /between 0.5 and 100 km/);
  assert.throws(() => buildCircuitFixture({ points: circle() }, silverstone, { trackId: "bad-width", halfWidthM: 20 }), /half width/);
});

test("converted closed circuit completes with both reference car models", async () => {
  const fixture = buildCircuitFixture({ points: circle(100, 160) }, silverstone, {
    trackId: "test-r100", halfWidthM: 8,
  });
  for (const carId of ["mazda-mx5-2024-sport", "red-bull-rb19-2023"]) {
    const cap = fixture.vehiclePresets[carId].dynamicVehicle.maxSpeedMps;
    const [run] = await simulateBaselineCaps(
      fixture, [cap, cap], () => {}, undefined, undefined, undefined,
      true, undefined, carId, [0, 0], 1,
    );
    assert.equal(run.outcome, "lap_complete", carId);
    assert.ok(run.lapTime > 0);
  }
});
