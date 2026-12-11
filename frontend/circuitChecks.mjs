import { readFileSync, writeFileSync } from "node:fs";
import { SANDBOX_TRACKS } from "./src/sandboxTracks.ts";
import { buildCircuitFixture } from "./src/circuitFixture.ts";
import { traceCircuit } from "./src/traceCircuit.ts";
import { simulateBaselineCaps } from "./src/sandboxSimulation.ts";
import { formatLapTime } from "./src/speed.ts";

const load = path => JSON.parse(readFileSync(new URL("./public/" + path, import.meta.url)));
const base = load("sandbox/silverstone.json");
const outlines = {};
for (const track of SANDBOX_TRACKS) {
  const fixture = track.file ? load("sandbox/" + track.file)
    : buildCircuitFixture(load("circuits/" + track.id + ".json"), base, { trackId: track.id });
  const length = fixture.baselinePath.samples.at(-1).s;
  const points = fixture.centerline.points;
  const step = Math.max(1, Math.floor(points.length / 300));
  outlines[track.id] = { path: traceCircuit(points.filter((_, i) => i % step === 0)), km: (length / 1000).toFixed(3) };
  if (process.argv.includes("--outlines")) continue;
  const results = [];
  for (const [id, preset] of Object.entries(fixture.vehiclePresets)) {
    const cap = preset.dynamicVehicle.maxSpeedMps;
    const [run] = await simulateBaselineCaps(fixture, [cap, cap], () => {}, undefined, undefined, undefined, true,
      undefined, id, undefined, 1);
    results.push(run.lapTime ? formatLapTime(run.lapTime) : [run.outcome, run.incident?.distanceM,run.incident?.speedKmh].join("/"));
    if (!run.lapTime || Math.abs(run.frames.at(-1)[7] - length) > 30) process.exitCode = 1;
  }
  console.log(track.id, outlines[track.id].km, ...results);
}
if (process.argv.includes("--outlines")) {
  writeFileSync(new URL("./public/circuits/outlines.json", import.meta.url), JSON.stringify(outlines) + "\n");
}
