import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { adaptivePathCurvature } from "../src/adaptiveCurvature.ts";

const readFixture = async (track) => JSON.parse(await readFile(new URL(`../public/sandbox/${track}.json`, import.meta.url), "utf8"));

test("adaptive curvature recovers the radius of the calibrated R50 circle", async () => {
  const fixture = await readFixture("circle-r50");
  const curvature = adaptivePathCurvature(fixture.baselinePath.samples);
  const radii = curvature.slice(20, -20).map((value) => 1 / Math.abs(value));
  const meanRadius = radii.reduce((sum, value) => sum + value, 0) / radii.length;
  assert.ok(Math.abs(meanRadius - 50) < 0.2, `expected 50 m, got ${meanRadius.toFixed(2)} m`);
  assert.ok(Math.max(...curvature) - Math.min(...curvature) < 0.00015, "curvature should remain stable around the circle");
  assert.equal(curvature.length, fixture.baselinePath.samples.length, "duplicate endpoint remains represented");
});

test("adaptive curvature identifies the oval radii and its straight", async () => {
  const fixture = await readFixture("oval-100x60");
  const samples = fixture.baselinePath.samples;
  const curvature = adaptivePathCurvature(samples);
  const radius30 = 1 / Math.abs(curvature[0]);
  const straight = Math.max(...curvature.slice(115, 200).map(Math.abs));
  assert.ok(Math.abs(radius30 - 30) < 0.5, `oval end radius should be 30 m, got ${radius30.toFixed(2)}`);
  assert.ok(straight < 0.002, `straight should remain close to zero curvature, got ${straight}`);
  assert.ok(Math.abs(1 / Math.abs(curvature[320]) - 30) < 0.5, "the opposite oval bend should have the same radius");
});

test("adaptive curvature resolves a tight mapped corner more locally than the old 90 m chord", async () => {
  const fixture = await readFixture("silverstone");
  const samples = fixture.baselinePath.samples;
  const curvature = adaptivePathCurvature(samples);
  const index = 100;
  const oldRadius = 1 / Math.abs(samples[index].curvature);
  const adaptiveRadius = 1 / Math.abs(curvature[index]);
  assert.ok(adaptiveRadius < oldRadius * 0.85, `${adaptiveRadius.toFixed(1)} m should resolve tighter than old ${oldRadius.toFixed(1)} m estimate`);
  assert.ok(Number.isFinite(adaptiveRadius) && adaptiveRadius > 10, "local mapped radius should stay physically bounded");
});

test("median filtering limits isolated coordinate noise on a circular path", () => {
  const count = 480;
  const radius = 60;
  const points = Array.from({ length: count + 1 }, (_, index) => {
    const angle = (2 * Math.PI * index) / count;
    const noise = index > 0 && index < count && index % 19 === 0 ? 0.45 : 0;
    return { x: (radius + noise) * Math.cos(angle), y: (radius + noise) * Math.sin(angle), s: radius * angle };
  });
  const curvature = adaptivePathCurvature(points);
  const error = curvature.slice(30, -30).map((value) => Math.abs(Math.abs(value) - 1 / radius));
  const averageError = error.reduce((sum, value) => sum + value, 0) / error.length;
  assert.ok(averageError < 0.001, `mean curvature error ${averageError}`);
  assert.ok(curvature.every(Number.isFinite));
});
