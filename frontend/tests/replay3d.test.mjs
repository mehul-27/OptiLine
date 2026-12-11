import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Box3, Vector3 } from "three";
import { createReplayCircuit } from "../src/replayCircuit.ts";
import { createReplayCar } from "../src/replayCars.ts";
import { cameraPose } from "../src/replayCamera.ts";

test("trackside cuts are stable through a seek and chase follows the heading", () => {
  const frames = Array.from({length: 21}, (_, i) => [i, 0, i*10, Math.PI/2, 10, 0, 0, i*10]);
  const pose = i => cameraPose("Trackside", frames[i], frames, 0, 1);
  const start = pose(0);
  assert.deepEqual(start.position, pose(9).position);
  assert.notDeepEqual(start.position, pose(10).position);
  assert.ok(pose(20).position.every(Number.isFinite));
  assert.deepEqual(start, pose(0));
  const chase = cameraPose("Chase", frames[0], frames, 0, 1);
  assert.ok(chase.position[2] > 0 && chase.target[2] < 0);
  assert.ok(cameraPose("Drone", frames[0], frames, 0, 1).position[1] > chase.position[1]);
});

test("models have four wheels, brake indicators and car-specific dimensions in metres", () => {
  for (const [id, length] of [["mazda-mx5-2024-sport",4], ["red-bull-rb19-2023",5.4],
    ["porsche-911-gt3-rs-992",4.57], ["toyota-gr86-6mt",4.265]]) {
    const car = createReplayCar(id, 0xff3311);
    assert.equal(car.children.filter(c => c.name === "wheel").length, 4);
    assert.equal(car.userData.brakeLights.length, 2);
    const size = new Box3().setFromObject(car).getSize(new Vector3());
    assert.ok(Math.abs(size.x - length) < 0.2);
    assert.ok(size.z < 2.1 && size.z > 1.5);
    assert.ok(size.y > 1 && size.y < 1.55);
  }
});

test("Silverstone and Monaco surfaces follow both replay rails and have finite geometry", () => {
  for (const circuit of ["silverstone","monaco-mapped"]) {
    const {track} = JSON.parse(readFileSync(new URL("../public/sandbox/" + circuit + ".json", import.meta.url)));
    const scene = createReplayCircuit(track);
    const road = scene.children.find(c => c.material?.color?.getHex() === 0x343837);
    const vertices = road.geometry.attributes.position;
    assert.equal(vertices.count, track.inner.length * 2);
    assert.ok(Math.abs(vertices.getX(2) - track.outer.at(-1)[0]) < 0.001);
    assert.ok(Math.abs(vertices.getZ(3) + track.inner[1][1]) < 0.001);
    scene.traverse(obj => {
      if (obj.geometry) assert.ok(obj.geometry.attributes.position.array.every(Number.isFinite));
      if (obj.isInstancedMesh) assert.ok(obj.instanceMatrix.array.every(Number.isFinite));
    });
  }
});
