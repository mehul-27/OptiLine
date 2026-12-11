import { readFileSync } from "node:fs";
import { simulateBaselineCaps } from "./src/sandboxSimulation.ts";

import { formatLapTime } from "./src/speed.ts";

console.log("track car driver planner result departure_m peak_kmh brake_5pct_s");
const modes = process.argv.slice(2);
for (const track of ["silverstone", "monaco-mapped", "circle-r50", "oval-100x60"]) {
  const fixture = JSON.parse(readFileSync(new URL(`./public/sandbox/${track}.json`, import.meta.url)));
  for (const [id, preset] of Object.entries(fixture.vehiclePresets)) {
    const cap = preset.dynamicVehicle.maxSpeedMps;
    const cases = [["preset", undefined]];
    if (track === "silverstone" && id === "red-bull-rb19-2023") {
      cases.push(["aggressive", { gripUse: 0.8, brakingPreviewM: 77, steeringPreviewS: 1.06 }]);
    }
    for (const [name, tuning] of cases) {
      for (const planner of modes.length ? modes : ["legacy", "adaptive"]) {
        const [run] = await simulateBaselineCaps(
          { ...fixture, planner }, [cap, cap], () => {}, undefined, undefined, undefined,
          true, undefined, id, [0, 0], 1, [tuning],
        );
        const peak = Math.max(...run.frames.map(frame => frame[4])) * 3.6;
        const braking = run.frames.filter(frame => frame[6] >= 0.05).length * fixture.dtS;
        console.log(track, id, name, planner, run.lapTime === null ? run.outcome : formatLapTime(run.lapTime),
          run.incident?.distanceM ?? "-", peak.toFixed(1), braking.toFixed(1));
      }
    }
  }
}
