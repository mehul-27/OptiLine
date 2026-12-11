import assert from "node:assert/strict";
import test from "node:test";
import { deltaAtSharedDistance, firstPassages } from "../src/lapDelta.ts";
import { formatLapTime } from "../src/speed.ts";

test("formats lap result times as minutes, seconds and milliseconds", () => {
  assert.equal(formatLapTime(86.72), "1:26.720");
  assert.equal(formatLapTime(9.007), "0:09.007");
  assert.equal(formatLapTime(59.9996), "1:00.000");
  assert.equal(formatLapTime(120.125), "2:00.125");
});

function trace(points) {
  return firstPassages(points.map(([time, distance]) => [time, 0, 0, 0, 0, 0, 0, distance]));
}

test("compares the elapsed times at the distance reached by both cars", () => {
  const a = trace([[0, 0], [2, 10], [4, 20]]);
  const b = trace([[0, 0], [1, 10], [2, 20]]);
  assert.equal(deltaAtSharedDistance(a, b, 5, 10), -0.5);
  assert.equal(deltaAtSharedDistance(b, a, 20, 10), 1);
  assert.equal(deltaAtSharedDistance(a, b, 0, 0), 0);
});

test("preserves the first arrival and accounts for a stopped or reversing car", () => {
  const a = trace([[0, 0], [1, 10], [2, 10], [3, 5], [5, 15]]);
  const b = trace([[0, 0], [1, 10], [2, 15], [3, 20]]);
  assert.equal(deltaAtSharedDistance(a, b, 10, 10), 0);
  assert.equal(deltaAtSharedDistance(a, b, 12.5, 20), -3);
  assert.equal(deltaAtSharedDistance(a, b, 99, 99), -3);
});
