import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { analyzeRacingLine } from "../src/racingLine.ts";

async function replay(name) {
  return JSON.parse(await readFile(new URL(`../public/replays/${name}.json`, import.meta.url), "utf8"));
}

test("replay reference line follows recorded cars and yields corner windows on two tracks", async () => {
  for (const name of ["silverstone", "spa"]) {
    const recording = await replay(name);
    const run = recording.runs.agent ?? recording.runs.fastBaseline ?? Object.values(recording.runs)[0];
    const analysis = analyzeRacingLine(recording, { a: run });
    const samples = analysis.lineByRun.a;
    assert.ok(samples.length > 1000, `${name} should retain a detailed full lap line`);
    assert.ok(analysis.corners.length >= 8, `${name} should expose a useful set of corners`);
    assert.ok(Math.abs(samples.at(-1).distanceM - recording.lengthM) < 20, `${name} distance should align with the track length`);
    assert.ok(Math.max(...samples.map((sample) => Math.abs(sample.lateralOffsetM))) < 10, `${name} reference should follow the recorded car`);
    assert.equal(samples.filter((sample) => sample.clearanceM < 0).length, 0, `${name} replay should stay inside the sampled edges`);
    for (const corner of analysis.corners) {
      assert.ok(corner.surface.length >= 6, `${name} corners should expose a road-surface polygon`);
      const half = corner.surface.length / 2;
      assert.ok(half >= 3);
      // Surface is one track edge entry-to-exit followed by the opposite edge in reverse.
      const leftEdge = corner.surface.slice(0, half);
      const rightEdge = corner.surface.slice(half).reverse();
      assert.ok(leftEdge[0].every(Number.isFinite) && rightEdge[0].every(Number.isFinite));
      assert.ok(Math.hypot(leftEdge[0][0] - rightEdge[0][0], leftEdge[0][1] - rightEdge[0][1]) > 2,
        `${name} hover target should span the track at entry`);
      assert.ok(Math.hypot(leftEdge.at(-1)[0] - rightEdge.at(-1)[0], leftEdge.at(-1)[1] - rightEdge.at(-1)[1]) > 2,
        `${name} hover target should span the track at exit`);
      assert.ok(corner.samplesByRun.a.length > 0);
      assert.ok(corner.apexByRun.a.insideEdgePoint);
      assert.ok(corner.apexByRun.a.insideClearanceM >= 0);
      for (let i = 1; i < corner.samplesByRun.a.length; i += 1) {
        const prev = ((corner.samplesByRun.a[i - 1].distanceM - corner.startDistanceM) + recording.lengthM) % recording.lengthM;
        const next = ((corner.samplesByRun.a[i].distanceM - corner.startDistanceM) + recording.lengthM) % recording.lengthM;
        assert.ok(next >= prev, `${name} corner samples should be ordered from entry, including seam-crossing windows`);
      }
    }
  }
});

test("track-relative lateral offset uses centreline tangent despite body yaw", () => {
  const n = 128;
  const lengthM = 400;
  const points = Array.from({ length: n }, (_, i) => {
    const theta = 2 * Math.PI * i / n;
    const x = 80 * Math.cos(theta);
    const y = 50 * Math.sin(theta);
    const tx = -80 * Math.sin(theta);
    const ty = 50 * Math.cos(theta);
    const magnitude = Math.hypot(tx, ty);
    const nx = -ty / magnitude;
    const ny = tx / magnitude;
    return { theta, x, y, nx, ny };
  });
  const cumulative = new Array(n).fill(0);
  for (let i = 1; i < n; i += 1) cumulative[i] = cumulative[i - 1] + Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
  const perimeter = cumulative[n - 1] + Math.hypot(points[0].x - points[n - 1].x, points[0].y - points[n - 1].y);
  const inner = points.map(({ x, y, nx, ny }) => [x - 6 * nx, y - 6 * ny]);
  const outer = points.map(({ x, y, nx, ny }) => [x + 6 * nx, y + 6 * ny]).reverse();
  const makeRun = (offset) => ({
    label: "synthetic", outcome: "lap_complete", lapTime: null, speedCapMps: 50,
    frames: points.map(({ theta, x, y, nx, ny }, i) => {
      const tangent = Math.atan2(50 * Math.cos(theta), -80 * Math.sin(theta));
      return [i * 0.1, x + offset * nx, y + offset * ny, tangent + 0.4, 20, 0.5, 0.1, lengthM * cumulative[i] / perimeter];
    }),
  });
  const analysis = analyzeRacingLine({ lengthM, track: { outer, inner } }, { a: makeRun(2), b: makeRun(-2) });
  const a = analysis.lineByRun.a;
  const b = analysis.lineByRun.b;
  assert.ok(a.every((sample) => sample.lateralOffsetM > 1.8 && sample.lateralOffsetM < 2.2));
  assert.ok(b.every((sample) => sample.lateralOffsetM < -1.8 && sample.lateralOffsetM > -2.2));
  assert.ok(analysis.corners.length > 0);
  const corner = analysis.corners[0];
  assert.ok(corner.apexByRun.a.insideClearanceM < corner.apexByRun.b.insideClearanceM);
  assert.ok(corner.apexByRun.a.insideEdgePoint);
});
