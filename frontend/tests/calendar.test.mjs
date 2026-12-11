import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import test from "node:test";
import { SANDBOX_TRACKS } from "../src/sandboxTracks.ts";
import { buildCircuitFixture } from "../src/circuitFixture.ts";
import { simulateBaselineCaps } from "../src/sandboxSimulation.ts";
import { traceCircuit } from "../src/traceCircuit.ts";

const load = file => JSON.parse(readFileSync(new URL("../public/" + file, import.meta.url)));
const base = load("sandbox/silverstone.json");

test("all 23 rounds and the four extras resolve to distinct layouts and previews", () => {
  const rounds = SANDBOX_TRACKS.filter(t => t.round);
  assert.deepEqual(rounds.map(t => t.round), Array.from({length: 23}, (_,i) => i + 1));
  assert.equal(rounds[15].name, "Sepang");
  assert.equal(rounds[13].name, "Madrid");
  const outlines = load("circuits/outlines.json");
  assert.equal(new Set(SANDBOX_TRACKS.map(t => outlines[t.id].path)).size, 27);
  for (const track of SANDBOX_TRACKS) {
    const fixture = track.file ? load("sandbox/" + track.file)
      : buildCircuitFixture(load("circuits/" + track.id + ".json"), base, {trackId: track.id});
    const length = fixture.baselinePath.samples.at(-1).s;
    assert.equal(fixture.trackId, track.id);
    assert.equal(outlines[track.id].km, (length / 1000).toFixed(3));
    const points = fixture.centerline.points;
    const step = Math.max(1, Math.floor(points.length / 300));
    assert.equal(outlines[track.id].path, traceCircuit(points.filter((_, i) => i % step === 0)));
    if (track.round) assert.ok(length > 3000 && length < 7200);
  }
});

test("Suzuka follows the right branch on both passes through the bridge", async () => {
  const fixture = buildCircuitFixture(load("circuits/japan.json"), base, {trackId: "japan"});
  const id = "red-bull-rb19-2023";
  const cap = fixture.vehiclePresets[id].dynamicVehicle.maxSpeedMps;
  const [run] = await simulateBaselineCaps(fixture, [cap,cap], () => {}, undefined, undefined, undefined, true, undefined, id, undefined, 1);
  assert.equal(run.outcome, "lap_complete");
  for (let i = 1; i < run.frames.length; i++) {
    assert.ok(Math.abs(run.frames[i][7] - run.frames[i-1][7]) < 15);
  }
  assert.ok(Math.abs(run.frames.at(-1)[7] - fixture.baselinePath.samples.at(-1).s) < 15);
});
