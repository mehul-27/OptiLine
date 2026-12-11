import * as THREE from "three";
import type { Frame, Replay, Run } from "./ReplayPlayer";
import { cameraPose, type CameraMode } from "./replayCamera";
import { createReplayCar } from "./replayCars";
import { createReplayCircuit } from "./replayCircuit";
import { comparisonPresentation } from "./ghostPresentation";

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
  const markerCanvas = document.createElement("canvas");
  markerCanvas.width = 256; markerCanvas.height = 160;
  const markerContext = markerCanvas.getContext("2d");
  if (markerContext) {
    markerContext.fillStyle = color === 0xff3928 ? "#ff3928" : "#239bfa";
    markerContext.strokeStyle = "#11161b"; markerContext.lineWidth = 16;
    markerContext.beginPath(); markerContext.roundRect(40, 14, 176, 132, 30);
    markerContext.fill(); markerContext.stroke();
    markerContext.fillStyle = "white"; markerContext.font = "bold 104px Arial";
    markerContext.textAlign = "center"; markerContext.textBaseline = "middle";
    markerContext.fillText(color === 0xff3928 ? "A" : "B", 128, 80);
  }
  const markerTexture = new THREE.CanvasTexture(markerCanvas);
  markerTexture.colorSpace = THREE.SRGBColorSpace;
  const marker = new THREE.Sprite(new THREE.SpriteMaterial({
    map: markerTexture, transparent: true, depthTest: false, depthWrite: false, sizeAttenuation: false,
  }));
  marker.position.set(car.userData.wheelbaseM / 2, 1.65, 0);
  // Keep the tags legible in drone view without enlarging them in close-ups.
  // Offset the tags in screen space, never the simulated positions.
  marker.center.set(color === 0xff3928 ? 0.94 : 0.06, -0.35);
  marker.visible = false;
  car.add(marker);
  marker.renderOrder = 4;
  const shadow = new THREE.Mesh(new THREE.CircleGeometry(1, 32),
    new THREE.MeshBasicMaterial({ color: 0x121618, transparent: true, opacity: 0.39, depthWrite: false }));
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.set(formula ? 1.7 : 1.15, 0.018, 0.08);
  shadow.scale.set(formula ? 3 : 2.25, 1.04, 1);
  car.add(shadow);
  const ghostMaterials = new Map<THREE.Material, THREE.Material>();
  const meshMaterials = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
  car.traverse(object => {
    if (!(object instanceof THREE.Mesh)) return;
    meshMaterials.set(object, object.material);
  });
  function ghostMaterial(source: THREE.Material) {
    let faded = ghostMaterials.get(source);
    if (!faded) {
      faded = source.clone();
      faded.transparent = true;
      faded.opacity = 0.58;
      faded.depthWrite = false;
      // Equal-depth surfaces belong to the focused car when poses coincide.
      faded.depthFunc = THREE.LessDepth;
      if (faded instanceof THREE.MeshStandardMaterial) {
        faded.emissive.set(color);
        faded.emissiveIntensity = 0.22;
      }
      ghostMaterials.set(source, faded);
    }
    return faded;
  }
  let ghosted = false;
  function setGhost(next: boolean) {
    if (ghosted === next) return;
    ghosted = next;
    for (const [mesh, source] of meshMaterials) {
      mesh.material = !next ? source : Array.isArray(source) ? source.map(ghostMaterial) : ghostMaterial(source);
      mesh.renderOrder = next ? 2 : 0;
    }
  }
  function dispose() {
    setGhost(false);
    for (const material of ghostMaterials.values()) material.dispose();
    const spriteMaterial = marker.material as THREE.SpriteMaterial;
    spriteMaterial.map?.dispose();
    spriteMaterial.dispose();
  }
  return { car, trace, dispose, marker, update(frame: Frame, position: readonly [number, number, number],
    active: boolean, mode: LineMode, labelVisible: boolean) {
    car.position.set(...position);
    car.rotation.y = frame[3];
    setGhost(!active && labelVisible);
    for (const wheel of wheels) wheel.rotation.z = -frame[7] / Math.max(0.01, Number(wheel.position.y));
    for (const lamp of car.userData.brakeLights as THREE.Mesh[]) {
      if (lamp.material instanceof THREE.MeshStandardMaterial) {
        lamp.material.emissive.setHex(frame[6] > 0.05 ? 0xff2112 : 0x180000);
      }
    }
    trace.update(mode, active);
    marker.visible = labelVisible;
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
    const presentation = comparisonPresentation(primary, secondary, focus);
    a.update(primary, presentation.primaryPosition, presentation.ghost !== "a", lines, presentation.showMarkers);
    if (secondary && b && presentation.secondaryPosition) {
      b.update(secondary, presentation.secondaryPosition, presentation.ghost !== "b", lines, presentation.showMarkers);
    }
    const isB = focus === "b" && secondary && other;
    const pose = cameraPose(shot.camera, isB ? secondary : primary, isB ? other.frames : run.frames, shot.orbit, shot.zoom);
    camera.position.set(...pose.position);
    camera.lookAt(...pose.target);
    camera.fov = pose.fov;
    camera.updateProjectionMatrix();
    if (b && presentation.showMarkers) {
      const unit = 2 / (Math.max(1, canvas.clientHeight) * camera.projectionMatrix.elements[5]);
      a.marker.scale.set(38 * unit, 24 * unit, 1);
      b.marker.scale.copy(a.marker.scale);
    }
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
    a.dispose();
    b?.dispose();
    disposeScene(scene);
    a.trace.dispose();
    b?.trace.dispose();
    renderer.dispose();
  }};
}
