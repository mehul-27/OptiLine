import test from "node:test";
import assert from "node:assert/strict";
import { comparisonPresentation } from "../src/ghostPresentation.ts";

const frame = (x, y, heading = 0) => [0, x, y, heading, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0];

test("comparison cars stay on exact physics positions when coincident", () => {
  const a = frame(125, 940, 1.2), b = frame(125, 940, 1.2);
  const poseA = comparisonPresentation(a, b, "b");
  assert.deepEqual(poseA.primaryPosition, [125, 0, -940]);
  assert.deepEqual(poseA.secondaryPosition, [125, 0, -940]);
  assert.equal(poseA.showMarkers, true);
  assert.equal(poseA.ghost, "a");
  const poseB = comparisonPresentation(a, b, "a");
  assert.deepEqual(poseB.primaryPosition, poseA.primaryPosition);
  assert.deepEqual(poseB.secondaryPosition, poseA.secondaryPosition);
  assert.equal(poseB.ghost, "b");
});

test("comparison labels appear for close cars and clear when separated", () => {
  assert.equal(comparisonPresentation(frame(0, 0), frame(6, 0), "a").showMarkers, true);
  assert.equal(comparisonPresentation(frame(0, 0), frame(10, 0), "a").showMarkers, false);
  assert.equal(comparisonPresentation(frame(0, 0), undefined, "a").showMarkers, false);
});
