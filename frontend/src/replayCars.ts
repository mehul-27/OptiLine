import * as THREE from "three";

const UP = new THREE.Vector3(0, 1, 0);
const trimColor = 0xf5efe4;
const tyreMat = new THREE.MeshStandardMaterial({ color: 0x17191b, roughness: 0.86 });
const rubberSide = new THREE.MeshStandardMaterial({ color: 0x343638, roughness: 0.92 });
const rimMat = new THREE.MeshStandardMaterial({ color: 0xc7c7c3, metalness: 0.72, roughness: 0.3 });
const glassMat = new THREE.MeshStandardMaterial({ color: 0x142831, metalness: 0.22, roughness: 0.2, transparent: true, opacity: 0.72, side: THREE.DoubleSide });
const darkMat = new THREE.MeshStandardMaterial({ color: 0x101417, roughness: 0.68 });
const lightMat = new THREE.MeshStandardMaterial({ color: 0xffd48a, emissive: 0x9d5018, roughness: 0.25 });

function material(color: number, roughness = 0.36, metalness = 0.22) {
  return new THREE.MeshStandardMaterial({ color, roughness, metalness });
}

function box(parent: THREE.Group, size: [number, number, number], position: [number, number, number], mat: THREE.Material) {
  const geometry = new THREE.BoxGeometry(...size);
  const mesh = new THREE.Mesh(geometry, mat);
  mesh.position.set(...position);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

function ellipsoid(parent: THREE.Group, size: [number, number, number], position: [number, number, number], mat: THREE.Material) {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 10), mat);
  mesh.scale.set(size[0] / 2, size[1] / 2, size[2] / 2);
  mesh.position.set(...position);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

/** A smooth low polygon body lofted through cross sections along local +X. */
function hull(parent: THREE.Group, sections: readonly [x: number, halfWidth: number, bottom: number, top: number][], mat: THREE.Material) {
  const sides = 12;
  const vertices: number[] = [];
  const indices: number[] = [];
  for (const [x, width, bottom, top] of sections) {
    for (let side = 0; side < sides; side++) {
      const angle = (side / sides) * Math.PI * 2;
      vertices.push(x, (bottom + top) / 2 + Math.sin(angle) * (top - bottom) / 2, Math.cos(angle) * width);
    }
  }
  for (let section = 0; section < sections.length - 1; section++) {
    for (let side = 0; side < sides; side++) {
      const a = section * sides + side;
      const b = section * sides + (side + 1) % sides;
      const c = a + sides;
      const d = b + sides;
      indices.push(a, c, b, b, c, d);
    }
  }
  const end = (sections.length - 1) * sides;
  for (let i = 1; i < sides - 1; i++) {
    indices.push(0, i, i + 1, end, end + i + 1, end + i);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

function bar(parent: THREE.Group, from: THREE.Vector3, to: THREE.Vector3, radius: number, mat: THREE.Material, radial = 6) {
  const direction = new THREE.Vector3().subVectors(to, from);
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, direction.length(), radial), mat);
  mesh.position.copy(from).add(to).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(UP, direction.normalize());
  mesh.castShadow = true;
  parent.add(mesh);
  return mesh;
}

function wheel(parent: THREE.Group, x: number, z: number, radius: number, width: number, openWheel: boolean) {
  const axle = new THREE.Group();
  axle.name = "wheel";
  axle.position.set(x, radius, z);
  parent.add(axle);

  const tire = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, width, 18, 1), tyreMat);
  tire.rotation.x = Math.PI / 2;
  tire.castShadow = true;
  tire.receiveShadow = true;
  axle.add(tire);

  const rim = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.61, radius * 0.61, width * 1.035, 12, 1), rimMat);
  rim.rotation.x = Math.PI / 2;
  axle.add(rim);

  const hub = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.16, radius * 0.16, width * 1.08, 10), rubberSide);
  hub.rotation.x = Math.PI / 2;
  axle.add(hub);

  if (openWheel) {
    const sidewall = new THREE.Mesh(new THREE.TorusGeometry(radius * 0.88, 0.025, 5, 24), rubberSide);
    sidewall.position.z = Math.sign(z) * (width * 0.5 + 0.006);
    axle.add(sidewall);
  }
}

function addFormulaCar(color: number) {
  const root = new THREE.Group();
  root.name = "RB19 style open wheel car";
  const paint = material(color, 0.3, 0.3);
  const trim = material(trimColor, 0.32, 0.3);
  const carbon = material(0x171b1e, 0.58, 0.34);
  const accent = material(0xdac386, 0.32, 0.38);
  const wheelbase = 3.6;

  // Rear axle is the model origin. The front wing and nose point along +X.
  hull(root, [
    [-1.08, 0.36, 0.27, 0.58], [-0.7, 0.58, 0.22, 0.73], [-0.2, 0.67, 0.2, 0.75],
    [0.4, 0.56, 0.2, 0.72], [1.1, 0.47, 0.22, 0.69], [1.8, 0.39, 0.23, 0.63],
    [2.6, 0.3, 0.24, 0.55], [3.45, 0.23, 0.24, 0.48], [4.05, 0.15, 0.25, 0.42],
  ], paint);
  // Underfloor and a tapered front splitter.
  box(root, [3.3, 0.1, 1.32], [1.1, 0.17, 0], carbon);
  box(root, [0.42, 0.065, 1.78], [4.0, 0.24, 0], carbon);
  box(root, [0.38, 0.1, 1.62], [4.05, 0.36, 0], paint);
  box(root, [0.22, 0.07, 0.22], [4.03, 0.44, 0], trim);

  // Rear wing, beam wing, end plates and central exhaust.
  box(root, [0.4, 0.11, 1.72], [-0.92, 0.91, 0], carbon);
  box(root, [0.43, 0.075, 1.62], [-0.98, 1.16, 0], paint);
  for (const z of [-0.83, 0.83]) box(root, [0.42, 0.42, 0.055], [-0.93, 1.0, z], trim);
  box(root, [0.3, 0.055, 1.3], [-0.52, 0.67, 0], carbon);
  ellipsoid(root, [0.12, 0.09, 0.09], [-0.62, 0.59, 0], accent);

  // Four exposed slicks are placed at each axle with realistic relative size.
  for (const z of [-0.79, 0.79]) {
    wheel(root, 0, z, 0.36, 0.38, true);
    wheel(root, wheelbase, z, 0.36, 0.30, true);
  }

  // Side pods and cooling inlets.
  const brakeLights: THREE.Object3D[] = [];
  const brakeMat = new THREE.MeshStandardMaterial({ color: 0xaa1616, emissive: 0x180000, roughness: 0.28 });
  hull(root, [[-0.55, 0.53, 0.38, 0.71], [-0.15, 0.61, 0.35, 0.72], [0.55, 0.5, 0.32, 0.67], [1.05, 0.39, 0.33, 0.6]], paint);
  for (const side of [-1, 1]) {
    ellipsoid(root, [0.26, 0.15, 0.08], [0.63, 0.58, side * 0.385], carbon);
    // Double wishbone links, dark against the bright bodywork.
    for (const axle of [0, wheelbase]) {
      const z = side * (axle === 0 ? 0.77 : 0.78);
      bar(root, new THREE.Vector3(axle - 0.21, 0.52, side * 0.4), new THREE.Vector3(axle, 0.48, z), 0.027, carbon, 5);
      bar(root, new THREE.Vector3(axle + 0.2, 0.48, side * 0.37), new THREE.Vector3(axle, 0.42, z), 0.025, carbon, 5);
    }
  }

  // Cockpit, driver helmet and halo.
  ellipsoid(root, [0.9, 0.25, 0.53], [0.74, 0.68, 0], carbon);
  ellipsoid(root, [0.32, 0.3, 0.32], [0.56, 0.9, 0], accent);
  ellipsoid(root, [0.18, 0.075, 0.21], [0.68, 0.94, 0], darkMat);
  for (const side of [-1, 1]) {
    bar(root, new THREE.Vector3(0.95, 0.73, 0), new THREE.Vector3(1.0, 1.14, side * 0.43), 0.028, carbon);
    bar(root, new THREE.Vector3(1.0, 1.14, side * 0.43), new THREE.Vector3(0.58, 1.15, side * 0.46), 0.035, carbon);
    bar(root, new THREE.Vector3(0.58, 1.15, side * 0.46), new THREE.Vector3(0.49, 0.73, side * 0.3), 0.028, carbon);
  }
  bar(root, new THREE.Vector3(0.49, 1.15, -0.45), new THREE.Vector3(0.49, 1.15, 0.45), 0.035, carbon);

  // Small highlights and floor-edge vanes make the shape readable from a chase camera.
  for (const side of [-1, 1]) {
    box(root, [0.55, 0.055, 0.035], [1.14, 0.32, side * 0.48], accent);
    box(root, [0.08, 0.08, 0.08], [4.12, 0.4, side * 0.48], lightMat);
    box(root, [0.23, 0.12, 0.045], [-0.85, 0.97, side * 0.86], carbon);
    const brake = box(root, [0.055, 0.1, 0.19], [-0.93, 0.86, side * 0.66], brakeMat);
    brake.name = "brakeLight";
    brakeLights.push(brake);
  }
  root.userData.wheelbaseM = wheelbase;
  root.userData.vehicleKind = "formula";
  root.userData.brakeLights = brakeLights;
  return root;
}

function addRoadster(color: number) {
  const root = new THREE.Group();
  root.name = "MX-5 style roadster";
  const paint = material(color, 0.29, 0.24);
  const trim = material(trimColor, 0.38, 0.28);
  const chrome = material(0xb8c3c4, 0.24, 0.75);
  const dark = material(0x17191a, 0.66, 0.18);
  const wheelbase = 2.31;

  // Roadster shell, oriented with the front at +X and rear axle at the origin.
  hull(root, [
    [-0.84, 0.46, 0.36, 0.78], [-0.58, 0.69, 0.3, 0.95], [-0.1, 0.77, 0.28, 1.0],
    [0.5, 0.76, 0.28, 1.02], [1.04, 0.72, 0.3, 1.0], [1.48, 0.67, 0.32, 0.91],
    [1.92, 0.66, 0.34, 0.8], [2.31, 0.64, 0.33, 0.72], [2.78, 0.57, 0.32, 0.63],
    [3.13, 0.47, 0.31, 0.49],
  ], paint);
  for (const z of [-0.72, 0.72]) {
    wheel(root, 0, z, 0.31, 0.22, false);
    wheel(root, wheelbase, z, 0.3, 0.21, false);
  }

  // Low windscreen frame and swept glass, plus open cockpit and bucket seats.
  const a = new THREE.Vector3(1.47, 0.94, -0.59);
  const b = new THREE.Vector3(1.47, 0.94, 0.59);
  const c = new THREE.Vector3(1.10, 1.28, 0.49);
  const d = new THREE.Vector3(1.10, 1.28, -0.49);
  const pane = new THREE.BufferGeometry().setFromPoints([a, b, c, d]);
  pane.setIndex([0, 1, 2, 0, 2, 3]);
  pane.computeVertexNormals();
  root.add(new THREE.Mesh(pane, glassMat));
  bar(root, c, d, 0.035, trim);
  const brakeLights: THREE.Object3D[] = [];
  const brakeMat = new THREE.MeshStandardMaterial({ color: 0xb51f1c, emissive: 0x180000, roughness: 0.25 });
  for (const side of [-1, 1]) {
    bar(root, new THREE.Vector3(1.45, 0.9, side * 0.6), new THREE.Vector3(1.10, 1.28, side * 0.49), 0.035, trim);
    // Small mirror pods at the A pillars.
    ellipsoid(root, [0.17, 0.1, 0.13], [1.38, 0.96, side * 0.76], paint);
    // Roadster suspension and visible brake hub accents.
    const z = side * 0.7;
    for (const axle of [0, wheelbase]) {
      bar(root, new THREE.Vector3(axle - 0.16, 0.48, side * 0.46), new THREE.Vector3(axle, 0.42, z), 0.026, dark, 5);
      bar(root, new THREE.Vector3(axle + 0.16, 0.44, side * 0.46), new THREE.Vector3(axle, 0.38, z), 0.024, dark, 5);
    }
  }
  // Dashboard, seats, roll hoops and a thin rear deck.
  box(root, [0.28, 0.16, 1.12], [1.0, 0.93, 0], dark);
  for (const side of [-1, 1]) {
    ellipsoid(root, [0.58, 0.2, 0.48], [0.48, 0.85, side * 0.31], dark);
    bar(root, new THREE.Vector3(-0.18, 0.77, side * 0.39), new THREE.Vector3(-0.2, 1.18, side * 0.4), 0.035, chrome);
    bar(root, new THREE.Vector3(-0.2, 1.18, side * 0.4), new THREE.Vector3(0.13, 1.18, side * 0.4), 0.035, chrome);
  }
  box(root, [0.32, 0.1, 1.08], [-0.47, 0.86, 0], paint);
  box(root, [0.13, 0.17, 1.24], [-0.74, 0.38, 0], paint);
  box(root, [0.07, 0.08, 1.22], [-0.78, 0.27, 0], dark);
  box(root, [0.05, 0.14, 0.38], [-0.85, 0.49, 0], trim);
  box(root, [0.17, 0.045, 1.06], [-0.68, 0.805, 0], dark);
  // Front grille, clear lamps, tail lamps and understated hood lines.
  box(root, [0.045, 0.2, 0.42], [3.12, 0.38, 0], dark);
  for (const side of [-1, 1]) {
    ellipsoid(root, [0.055, 0.13, 0.29], [2.98, 0.45, side * 0.37], lightMat);
    ellipsoid(root, [0.095, 0.105, 0.18], [-0.81, 0.635, side * 0.40], dark);
    const brake = ellipsoid(root, [0.055, 0.075, 0.14], [-0.875, 0.635, side * 0.40], brakeMat);
    brake.name = "brakeLight";
    brakeLights.push(brake);
    box(root, [0.9, 0.018, 0.018], [2.35, 0.64, side * 0.12], chrome);
  }
  root.userData.wheelbaseM = wheelbase;
  root.userData.vehicleKind = "roadster";
  root.userData.brakeLights = brakeLights;
  return root;
}

function addPerformanceCoupe(carId: string, color: number) {
  const porsche = carId === "porsche-911-gt3-rs-992";
  const root = new THREE.Group();
  root.name = porsche ? "Porsche 911 GT3 RS style coupe" : "Toyota GR86 style coupe";
  const paint = material(color, 0.24, 0.31);
  const dark = material(0x121619, 0.47, 0.28);
  const glass = new THREE.MeshStandardMaterial({color: 0x18303c, roughness: 0.18, metalness: 0.24, transparent: true, opacity: 0.78, side: THREE.DoubleSide});
  const trim = material(0xf5eee2, 0.3, 0.48);
  const gold = material(0xb9a079, 0.26, 0.72);
  const wheelbase = porsche ? 2.46 : 2.575;
  const nose = porsche ? 0.30 : 0;
  const front = wheelbase, rearWidth = porsche ? 0.86 : 0.78, frontWidth = porsche ? 0.81 : 0.75;

  // Local +X is forward. Origin and rolling wheels sit at the rear axle.
  hull(root, [
    [-1.06, rearWidth * 0.88, 0.34, 0.83], [-0.78, rearWidth, 0.29, 0.91],
    [-0.18, rearWidth * 0.96, 0.27, 0.84], [0.36, 0.80, 0.28, 0.76],
    [0.86, 0.73, 0.28, 0.72], [1.38, 0.70, 0.30, 0.72],
    [2.08, frontWidth * 0.92, 0.32, 0.69], [2.78, frontWidth * 0.78, 0.35, 0.61],
    [3.12 + nose, 0.51, 0.36, 0.53],
  ], paint);
  for (const side of [-1, 1]) {
    wheel(root, 0, side * (rearWidth - 0.06), porsche ? 0.355 : 0.335, 0.27, false);
    wheel(root, front, side * (frontWidth - 0.06), porsche ? 0.335 : 0.32, 0.245, false);
  }

  // Distinctive low fastback glazing built as dark, gently sloping panes.
  const roofFront = porsche ? 1.69 : 1.82;
  const roofRear = porsche ? -0.31 : -0.20;
  hull(root, [
    [roofRear - 0.20, 0.49, 0.78, 0.91],
    [roofRear + 0.17, 0.57, 0.72, 1.12],
    [0.12, 0.58, 0.68, 1.30],
    [roofFront - 0.62, 0.56, 0.65, 1.28],
    [roofFront + 0.05, 0.40, 0.74, 0.78],
  ], glass);
  // Black roof panel, visually separated from the large side glazing.
  hull(root, [
    [roofRear + 0.18, 0.405, 1.08, 1.12],
    [0.12, 0.47, 1.25, 1.31],
    [roofFront - 0.62, 0.45, 1.23, 1.29],
  ], dark);

  // Wide sills and contrasting splitter sharpen both coupe silhouettes.
  box(root, [1.55, 0.12, 0.055], [0.62, 0.36, rearWidth * 0.97], dark);
  box(root, [1.55, 0.12, 0.055], [0.62, 0.36, -rearWidth * 0.97], dark);
  box(root, [0.24, 0.06, 1.48], [3.08 + nose, 0.32, 0], dark);
  box(root, [0.18, 0.035, 0.9], [3.12 + nose, 0.38, 0], porsche ? trim : paint);
  // Pinned rear wing on 911 GT3 RS, subtle ducktail on GR86.
  if (porsche) {
    for (const side of [-1, 1]) {
      bar(root, new THREE.Vector3(-0.68, 0.87, side * 0.49), new THREE.Vector3(-0.63, 1.37, side * 0.72), 0.035, dark);
    }
    box(root, [0.4, 0.10, 1.72], [-0.56, 1.4, 0], dark);
    box(root, [0.32, 0.045, 1.62], [-0.55, 1.48, 0], paint);
    box(root, [0.37, 0.26, 0.055], [-0.56, 1.38, 0.85], trim);
    box(root, [0.37, 0.26, 0.055], [-0.56, 1.38, -0.85], trim);
  } else {
    box(root, [0.19, 0.11, 1.35], [-0.86, 0.93, 0], dark);
  }
  box(root, [0.18, 0.21, 1.38], [-0.96, 0.37, 0], dark);
  box(root, [0.07, 0.13, 0.40], [-1.055, 0.50, 0], trim);
  if (porsche) box(root, [0.06, 0.045, 1.47], [-1.05, 0.69, 0], material(0x951019));
  const brakes: THREE.Object3D[] = [];
  const brakeMat = new THREE.MeshStandardMaterial({color: 0xb51d19, emissive: 0x220000, roughness: 0.25});
  for (const side of [-1, 1]) {
    // Front lamps and signature continuous rear-light bar.
    ellipsoid(root, [0.12, 0.08, 0.28], [2.9 + nose, 0.53, side * 0.31], trim);
    ellipsoid(root, [0.055, 0.045, 0.25], [2.94 + nose, 0.56, side * 0.32], material(0xffe5a6, 0.2, 0.2));
    const lamp = ellipsoid(root, [0.055, 0.085, porsche ? 0.34 : 0.29], [-1.02, 0.69, side * 0.46], brakeMat);
    lamp.name = "brakeLight";
    brakes.push(lamp);
    // Door mirrors and forged wheel details.
    ellipsoid(root, [0.19, 0.12, 0.15], [1.17, 0.95, side * 0.49], paint);
    box(root, [0.48, 0.04, 0.025], [0.15, 0.58, side * (rearWidth * 0.95)], gold);
  }
  root.userData.wheelbaseM = wheelbase;
  root.userData.vehicleKind = porsche ? "gt-coupe" : "sport-coupe";
  root.userData.brakeLights = brakes;
  return root;
}

/** Create a compact procedural replay model. Local +X points forward; the rear axle is the origin. */
export function createReplayCar(carId: string | undefined, color: number): THREE.Group {
  if (carId === "red-bull-rb19-2023") return addFormulaCar(color);
  if (carId === "porsche-911-gt3-rs-992" || carId === "toyota-gr86-6mt") return addPerformanceCoupe(carId, color);
  return addRoadster(color);
}
