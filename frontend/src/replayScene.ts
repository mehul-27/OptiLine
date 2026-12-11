import * as THREE from "three";
import type { Frame, Replay, Run } from "./ReplayPlayer";
import { cameraPose, type CameraMode } from "./replayCamera";
import { createReplayCar } from "./replayCars";
import { createReplayCircuit } from "./replayCircuit";

export type LineMode = "Inputs" | "Drivers" | "Off";
export type Shot = {
  primary: Frame; secondary?: Frame; focus: "a" | "b";
  camera: CameraMode; lines: LineMode; zoom: number; orbit: number;
};

function roadTrace(frames: Frame[], color: number, y: number) {
  const positions: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];
  const signal = new THREE.Color();
  frames.forEach((frame, index) => {
    const [, x, north, angle, , throttle, brake] = frame;
    const dx = Math.sin(angle) * 0.14;
    const dz = Math.cos(angle) * 0.14;
    positions.push(x - dx, y, -north - dz, x + dx, y, -north + dz);
    signal.setHex(brake > 0.05 ? 0xff3727 : throttle > 0.05 ? 0x35edaa : 0xffdc75);
    for (let i = 0; i < 2; i++) colors.push(signal.r, signal.g, signal.b);
    const j = index * 2;
    if (j) indices.push(j - 2, j - 1, j, j, j - 1, j + 1);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  const input = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
  const solid = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(geometry, solid);
  return { mesh, update(mode: LineMode, active: boolean) {
    mesh.visible = mode === "Drivers" || (mode === "Inputs" && active);
    mesh.material = mode === "Inputs" ? input : solid;
  }, dispose() { input.dispose(); solid.dispose(); } };
}

function vehicle(run: Run, color: number, height: number) {
  const car = createReplayCar(run.carId, color);
  const trace = roadTrace(run.frames, color, height);
  const wheels: THREE.Object3D[] = [];
  car.traverse(obj => { if (obj.name === "wheel") wheels.push(obj); });
  const formula = run.carId === "red-bull-rb19-2023";
  const shadow = new THREE.Mesh(new THREE.CircleGeometry(1, 32),
    new THREE.MeshBasicMaterial({ color: 0x121618, transparent: true, opacity: 0.39, depthWrite: false }));
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.set(formula ? 1.7 : 1.15, 0.018, 0.08);
  shadow.scale.set(formula ? 3 : 2.25, 1.04, 1);
  car.add(shadow);
  return { car, trace, update(frame: Frame, active: boolean, mode: LineMode, overlap: boolean) {
    car.position.set(frame[1], 0, -frame[2]);
    car.rotation.y = frame[3];
    car.visible = active || !overlap;
    for (const wheel of wheels) wheel.rotation.z = -frame[7] / (formula ? 0.36 : 0.31);
    for (const lamp of car.userData.brakeLights) {
      lamp.material.emissive.setHex(frame[6] > 0.05 ? 0xff2112 : 0x180000);
    }
    trace.update(mode, active);
  }};
}

function disposeScene(scene: THREE.Scene) {
  const materials = new Set<THREE.Material>();
  const geometries = new Set<THREE.BufferGeometry>();
  scene.traverse(object => {
    if (object instanceof THREE.InstancedMesh) object.dispose();
    if (object instanceof THREE.Mesh || object instanceof THREE.Line || object instanceof THREE.Points) {
      geometries.add(object.geometry);
      for (const mat of Array.isArray(object.material) ? object.material : [object.material]) materials.add(mat);
    }
  });
  for (const geometry of geometries) geometry.dispose();
  for (const material of materials) {
    for (const value of Object.values(material)) if (value instanceof THREE.Texture) value.dispose();
    material.dispose();
  }
}

export function createScene(canvas: HTMLCanvasElement, replay: Replay, run: Run, other?: Run) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.6));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.2, 800);
  scene.background = new THREE.Color(0xa6d6f0);
  scene.fog = new THREE.Fog(0xdce8eb, 70, 395);
  const sun = new THREE.DirectionalLight(0xffefce, 2.15);
  sun.position.set(90, 160, 60);
  scene.add(new THREE.HemisphereLight(0xf3faff, 0xdad6bc, 1.65), sun);
  const a = vehicle(run, 0xff3928, 0.065);
  const b = other && vehicle(other, 0x239bfa, 0.075);
  scene.add(createReplayCircuit(replay.track), a.car, a.trace.mesh);
  if (b) scene.add(b.car, b.trace.mesh);
  let last: Shot | undefined;
  function draw(shot: Shot) {
    last = shot;
    const {primary, secondary, focus, lines} = shot;
    // Hide the ghost only when its body would intersect the focused car.
    const dx = primary[1] - (secondary?.[1] ?? 0);
    const dy = primary[2] - (secondary?.[2] ?? 0);
    const cos = Math.cos(primary[3]), sin = Math.sin(primary[3]);
    const overlap = !!secondary && Math.abs(dx * sin - dy * cos) < 1.9
      && Math.abs(dx * cos + dy * sin) < (run.carId === "red-bull-rb19-2023" ? 5.4 : 4);
    a.update(primary, focus === "a", lines, overlap);
    if (secondary && b) b.update(secondary, focus === "b", lines, overlap);
    const isB = focus === "b" && secondary && other;
    const pose = cameraPose(shot.camera, isB ? secondary : primary, isB ? other.frames : run.frames, shot.orbit, shot.zoom);
    camera.position.set(...pose.position);
    camera.lookAt(...pose.target);
    camera.fov = pose.fov;
    camera.updateProjectionMatrix();
    renderer.render(scene, camera);
  }
  function resize() {
    const {clientWidth: width, clientHeight: height} = canvas;
    if (!width || !height) return;
    camera.aspect = width / height;
    renderer.setSize(width, height, false);
    if (last) draw(last);
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();
  return { draw, dispose() {
    observer.disconnect();
    disposeScene(scene);
    a.trace.dispose();
    b?.trace.dispose();
    renderer.dispose();
  }};
}
