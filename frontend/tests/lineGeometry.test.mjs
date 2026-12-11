import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { buildCircuitFixture } from "../src/circuitFixture.ts";
import { buildRacingLine, deriveCornerWindows, simulateBaselineCaps } from "../src/sandboxSimulation.ts";

const load = (path) => JSON.parse(readFileSync(new URL("../public/" + path, import.meta.url)));
const silverstone = load("sandbox/silverstone.json");
const fixtures = {
  Silverstone: silverstone,
  Monza: buildCircuitFixture(load("circuits/italy.json"), silverstone, { trackId: "italy" }),
};
const styles = ["wide-entry", "late-apex", "smooth-arc", "short-line", "early-apex"];
const modulo = (n, m) => ((n % m) + m) % m;

function offsetsFor(fixture, path) {
  const source = fixture.baselinePath.samples, count = source.length - 1;
  return path.points.map((point, i) => {
    const previous = source[(i - 1 + count) % count], next = source[(i + 1) % count];
    const dx = next.x - previous.x, dy = next.y - previous.y, length = Math.hypot(dx, dy);
    return -(dy / length) * (point[0] - source[i].x) + (dx / length) * (point[1] - source[i].y);
  });
}

function metrics(fixture, path) {
  const offsets = offsetsFor(fixture, path), source = fixture.baselinePath.samples, n = offsets.length;
  const secondDifference = offsets.map((v, i) =>
    offsets[(i + 1) % n] - 2 * v + offsets[(i - 1 + n) % n]);
  const rmsOffsetChange = Math.sqrt(secondDifference.reduce((sum, value) => sum + value ** 2, 0) / n);
  const lapLength = source[n].s;
  const corners = deriveCornerWindows(source.slice(0, n), lapLength);
  const straights = [];
  let reversals = 0;
  for (let i = 0; i < n; i++) {
    const sourceIndex = modulo(i + 6, n);
    if (Math.abs(source[sourceIndex].curvature) >= 0.0002) continue;
    const slope = (offsets[(sourceIndex + 1) % n] - offsets[modulo(sourceIndex - 6, n)]) / 12;
    if (Math.abs(slope) > 0.045) straights.push({ i, slope });
  }
  for (let i = 1; i < straights.length; i++) {
    if (straights[i].i - straights[i - 1].i <= 1
      && Math.sign(straights[i].slope) !== Math.sign(straights[i - 1].slope)) reversals++;
  }
  return { offsets, rmsOffsetChange, reversals, corners, lapLength };
}

function insideRing([x, y], ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function nearestIndex(samples, s) {
  return samples.reduce((best, sample, i) =>
    Math.abs(sample.s - s) < Math.abs(samples[best].s - s) ? i : best, 0);
}

for (const [track, fixture] of Object.entries(fixtures)) {
  test(`${track} racing lines are smooth, periodic and stay within the track`, () => {
    const source = fixture.baselinePath.samples;
    const count = source.length - 1;
    const outputs = [];
    for (const style of styles) {
      const path = buildRacingLine(fixture, style);
      assert.ok(path, `${track} ${style} path exists`);
      const result = metrics(fixture, path);
      outputs.push(path);
      assert.equal(path.points.length, count);
      assert.ok(path.cumulative.every((s, i) => i === 0 || s > path.cumulative[i - 1]));
      assert.ok(path.points.flat().every(Number.isFinite));
      assert.ok(result.offsets.every((offset, i) => {
        const previous = source[(i - 1 + count) % count], next = source[(i + 1) % count];
        const dx = next.x - previous.x, dy = next.y - previous.y, tangent = Math.hypot(dx, dy);
        const point = [source[i].x - dy / tangent * offset, source[i].y + dx / tangent * offset];
        return insideRing(point, fixture.track.outer) && !insideRing(point, fixture.track.inner);
      }), `all ${style} samples stay on the drivable surface`);
      assert.ok(result.rmsOffsetChange < 0.32, `${style} has no sharp steering zigzags, got ${result.rmsOffsetChange.toFixed(3)}`);
      assert.ok(result.reversals < 5, `${style} should not slalom on straights, got ${result.reversals} reversals`);
      assert.ok(Math.abs(path.samples.at(-1).x - path.samples[0].x) < 1e-9);
      assert.ok(Math.abs(path.samples.at(-1).y - path.samples[0].y) < 1e-9);
    }
    for (let a = 0; a < outputs.length; a++) for (let b = a + 1; b < outputs.length; b++) {
      const delta = outputs[a].points.reduce((best, p, i) =>
        Math.max(best, Math.hypot(p[0] - outputs[b].points[i][0], p[1] - outputs[b].points[i][1])), 0);
      assert.ok(delta > 0.12, `${styles[a]} and ${styles[b]} offer distinct experiments`);
    }
  });
}

test("wide entry moves outside before the apex and returns outward after", () => {
  for (const [track, fixture] of Object.entries(fixtures)) {
    const source = fixture.baselinePath.samples, n = source.length - 1, lapLength = source[n].s;
    const windows = deriveCornerWindows(source.slice(0, n), lapLength);
    const path = buildRacingLine(fixture, "wide-entry");
    const offsets = offsetsFor(fixture, path);
    const profiles = windows.map(corner => [-1.5, 0, 1.5].map(phase => {
      const index = nearestIndex(source.slice(0, n), modulo(corner.centerM + phase * corner.halfWidthM, lapLength));
      return offsets[index];
    }));
    const drivenCorner = profiles.find(([entry, apex, exit]) =>
      Math.abs(entry) > 1 && Math.abs(apex) > 1 && Math.abs(exit) > 1
      && Math.sign(entry) === Math.sign(exit) && Math.sign(entry) !== Math.sign(apex));
    assert.ok(drivenCorner, `${track} has a usable corner with outside entry, inside apex and outward exit`);
  }
});

test("adaptive line memory changes one learned corner and keeps a smooth arc elsewhere", () => {
  const fixture = silverstone, source = fixture.baselinePath.samples, n = source.length - 1, length = source[n].s;
  const corners = deriveCornerWindows(source.slice(0, n), length);
  const learned = corners.find(corner => corner.halfWidthM >= 35);
  assert.ok(learned);
  const baseline = buildRacingLine(fixture, "adaptive");
  const tuned = buildRacingLine(fixture, "adaptive", [
    { centerM: learned.centerM, halfWidthM: learned.halfWidthM, lineStyle: "late-apex" },
  ]);
  assert.ok(baseline && tuned);
  const difference = baseline.points.reduce((maximum, p, i) =>
    Math.max(maximum, Math.hypot(p[0] - tuned.points[i][0], p[1] - tuned.points[i][1])), 0);
  assert.ok(difference > 0.1);
  assert.ok(metrics(fixture, tuned).rmsOffsetChange < 0.32);
});

test("wide entry avoids the old repeated left-right steering corrections in a driven lap", async () => {
  const id = "mazda-mx5-2024-sport";
  const cap = silverstone.vehiclePresets[id].dynamicVehicle.maxSpeedMps;
  const [run] = await simulateBaselineCaps(silverstone, [cap, cap], () => {}, undefined, undefined,
    undefined, true, undefined, id, undefined, 1, undefined, undefined, ["wide-entry"]);
  assert.equal(run.lineStrategy, "wide-entry");
  assert.equal(run.outcome, "lap_complete");
  let last = 0, reversals = 0;
  for (let i = 1; i < run.frames.length; i++) {
    const change = run.frames[i][3] - run.frames[i - 1][3];
    const yaw = Math.atan2(Math.sin(change), Math.cos(change));
    if (Math.abs(yaw) <= 0.002) continue;
    if (last * yaw < 0) reversals++;
    last = yaw;
  }
  // Original planner gave 56 changes of turn direction on the same layout.
  assert.ok(reversals < 25, "turn direction changed " + reversals + " times");
});
