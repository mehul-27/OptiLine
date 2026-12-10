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

test("Silverstone runs match the independently generated Python reference", async () => {
  const trials = await simulateBaselineCaps(fixture, [12, 32], () => {});
  const [middle] = await simulateBaselineCaps(fixture, [20, 20], () => {});
  for (const run of [...trials, middle]) {
    const cap = run.speedCapMps;
    const reference = fixture.golden.baselineByCap[cap];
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
