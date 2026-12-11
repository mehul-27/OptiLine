import { addScenery } from "./replayScenery.ts";
import * as THREE from "three";
import type { Replay } from "./ReplayPlayer";

type Point = readonly [number, number];
type Vec2 = { x: number; z: number };

const world = ([x, y]: Point): Vec2 => ({ x, z: -y });
const mix = (a: Vec2, b: Vec2, t: number): Vec2 => ({ x: a.x + (b.x - a.x) * t, z: a.z + (b.z - a.z) * t });
const length = (a: Vec2, b: Vec2) => Math.hypot(b.x - a.x, b.z - a.z);

function ribbon(points: readonly [Vec2, Vec2][], material: THREE.Material, group: THREE.Group, lift = 0) {
  const positions: number[] = [];
  const indices: number[] = [];
  for (const [a, b] of points) positions.push(a.x, lift, a.z, b.x, lift, b.z);
  for (let i = 0; i < points.length; i++) {
    const next = (i + 1) % points.length;
    const a = i * 2, b = a + 1, c = next * 2, d = c + 1;
    indices.push(a, b, c, b, d, c);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, material);
  mesh.receiveShadow = true;
  group.add(mesh);
  return mesh;
}

function boundary(points: Vec2[], material: THREE.Material, group: THREE.Group, y: number) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points.map(p => new THREE.Vector3(p.x, y, p.z)));
  const line = new THREE.LineLoop(geometry, material);
  group.add(line);
}

function curbStrip(edges: readonly [Vec2, Vec2][], inset: number, side: "left" | "right", group: THREE.Group, red: THREE.Material, white: THREE.Material) {
  // Short alternate kerb panels are easier to read at racing replay scale than
  // a continuous painted stripe. Kerbs follow corners only.
  let travelled = 0;
  const redPositions: number[] = [];
  const whitePositions: number[] = [];
  const redIndices: number[] = [];
  const whiteIndices: number[] = [];
  for (let i = 0; i < edges.length; i++) {
    const next = (i + 1) % edges.length;
    const edge0 = edges[i][side === "left" ? 0 : 1];
    const edge1 = edges[next][side === "left" ? 0 : 1];
    const centre0 = mix(edges[i][0], edges[i][1], 0.5);
    const centre1 = mix(edges[next][0], edges[next][1], 0.5);
    const distance = length(centre0, centre1);
    const previous = edges[(i - 1 + edges.length) % edges.length];
    const following = edges[(i + 2) % edges.length];
    const h0 = Math.atan2(centre0.z - mix(previous[0], previous[1], 0.5).z, centre0.x - mix(previous[0], previous[1], 0.5).x);
    const h1 = Math.atan2(mix(following[0], following[1], 0.5).z - centre1.z, mix(following[0], following[1], 0.5).x - centre1.x);
    const turn = Math.abs(Math.atan2(Math.sin(h1 - h0), Math.cos(h1 - h0)));
    if (turn > 0.012) {
      const a0 = mix(edge0, centre0, inset);
      const a1 = mix(edge1, centre1, inset);
      const b0 = mix(edge0, centre0, inset + 0.085);
      const b1 = mix(edge1, centre1, inset + 0.085);
      // Subdivide distance so red and ivory bars remain close to equal length.
      const pieces = Math.max(1, Math.ceil(distance / 7));
      for (let piece = 0; piece < pieces; piece++) {
        const t0 = piece / pieces, t1 = (piece + 1) / pieces;
        const positions = Math.floor(travelled / 7 + piece) % 2 ? whitePositions : redPositions;
        const indices = positions === whitePositions ? whiteIndices : redIndices;
        const p0 = mix(a0, a1, t0), p1 = mix(b0, b1, t0);
        const p2 = mix(a0, a1, t1), p3 = mix(b0, b1, t1);
        const offset = positions.length / 3;
        positions.push(p0.x, 0.018, p0.z, p1.x, 0.018, p1.z, p2.x, 0.018, p2.z, p3.x, 0.018, p3.z);
        indices.push(offset, offset + 1, offset + 2, offset + 1, offset + 3, offset + 2);
      }
    }
    travelled += distance;
  }
  for (const [positions, indices, material] of [[redPositions, redIndices, red], [whitePositions, whiteIndices, white]] as const) {
    if (!positions.length) continue;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    group.add(new THREE.Mesh(geometry, material));
  }
}

/** Build a compact low-poly circuit scene from paired replay boundary rails. */
export function createReplayCircuit(track: Replay["track"]): THREE.Group {
  const group = new THREE.Group();
  group.name = "Replay circuit";
  const count = Math.min(track.outer.length, track.inner.length);
  if (count < 3) return group;

  // Replay fixtures store inner in the travel order and outer in reverse order.
  const outer = Array.from({ length: count }, (_, i) => world(track.outer[(count - i) % count]));
  const inner = track.inner.slice(0, count).map(world);
  const crossSections = Array.from({ length: count }, (_, i) => [outer[i], inner[i]] as [Vec2, Vec2]);
  const palette = {
    asphalt: new THREE.MeshStandardMaterial({ color: 0x343837, roughness: 0.94, metalness: 0.015, side: THREE.DoubleSide }),
    shoulder: new THREE.MeshStandardMaterial({ color: 0x667670, roughness: 1, side: THREE.DoubleSide }),
    grass: new THREE.MeshStandardMaterial({ color: 0x668350, roughness: 1 }),
    edge: new THREE.LineBasicMaterial({ color: 0xe8e0d0, transparent: true, opacity: 0.92 }),
    kerbRed: new THREE.MeshStandardMaterial({ color: 0xdf493d, roughness: 0.82, side: THREE.DoubleSide }),
    kerbWhite: new THREE.MeshStandardMaterial({ color: 0xe7e1d4, roughness: 0.82, side: THREE.DoubleSide }),
  };

  const xs = [...outer, ...inner].map(p => p.x), zs = [...outer, ...inner].map(p => p.z);
  const centreX = (Math.min(...xs) + Math.max(...xs)) / 2;
  const centreZ = (Math.min(...zs) + Math.max(...zs)) / 2;
  const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs));
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(span * 1.42 + 200, span * 1.42 + 200), palette.grass);
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(centreX, -0.24, centreZ);
  ground.receiveShadow = true;
  group.add(ground);
  addScenery(group, crossSections);

  // Continuous runoff bands follow both rails. Extend away from the track
  // centre independently at each sample so the ribbon cannot flip sides.
  for (const edgeIndex of [0, 1]) {
    const shoulderBand = crossSections.map(section => {
      const edgePoint = section[edgeIndex];
      const centre = mix(section[0], section[1], 0.5);
      const dx = edgePoint.x - centre.x, dz = edgePoint.z - centre.z;
      const magnitude = Math.hypot(dx, dz) || 1;
      const outside = { x: edgePoint.x + dx / magnitude * 2.4, z: edgePoint.z + dz / magnitude * 2.4 };
      return [edgePoint, outside] as [Vec2, Vec2];
    });
    ribbon(shoulderBand, palette.shoulder, group, -0.075);
  }
  const road = ribbon(crossSections, palette.asphalt, group, 0);
  // Project grain in world metres to keep a consistent scale on bends.
  const uv = crossSections.flatMap(pair => pair.flatMap(p => [p.x / 6, p.z / 6]));
  road.geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  const grain = new Uint8Array(128 * 128 * 4);
  let seed = 31;
  for (let i = 0; i < grain.length; i += 4) {
    seed = (1664525 * seed + 1013904223) >>> 0;
    grain.fill(185 + (seed >>> 26), i, i + 3);
    grain[i + 3] = 255;
  }
  const texture = new THREE.DataTexture(grain, 128, 128);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  palette.asphalt.map = texture;

  boundary(outer, palette.edge, group, 0.01);
  boundary(inner, palette.edge, group, 0.01);
  curbStrip(crossSections, 0.035, "left", group, palette.kerbRed, palette.kerbWhite);
  curbStrip(crossSections, 0.035, "right", group, palette.kerbRed, palette.kerbWhite);

  // Grandstands are deliberately kept away from the start area (where the
  // replay camera begins) and well beyond the rail. Their geometry is instanced
  // to keep draw calls low while still reading as stepped bleachers and shade.
  const gateA = world(track.gate.line[0]), gateB = world(track.gate.line[1]);
  const gateMidpoint = mix(gateA, gateB, 0.5);
  const standIndexes: number[] = [];
  for (let n = 0; n < 16 && standIndexes.length < 6; n++) {
    const index = Math.floor(n * count / 16);
    const center = mix(crossSections[index][0], crossSections[index][1], 0.5);
    if (length(center, gateMidpoint) < Math.max(65, span * 0.035)) continue;
    if (standIndexes.some(existing => length(mix(crossSections[existing][0], crossSections[existing][1], 0.5), center) < 75)) continue;
    const stand = mix(center, crossSections[index][0], 1 + 23 / (length(center, crossSections[index][0]) || 1));
    if (crossSections.some(pair => length(stand, mix(pair[0], pair[1], 0.5)) < 16 + length(...pair) / 2)) continue;
    standIndexes.push(index);
  }
  if (standIndexes.length) {
    const standMaterial = new THREE.MeshStandardMaterial({ color: 0x56564d, roughness: 0.94 });
    const seatMaterial = new THREE.MeshStandardMaterial({ color: 0xb6aa8d, roughness: 0.88 });
    const roofMaterial = new THREE.MeshStandardMaterial({ color: 0x292d2b, roughness: 0.82, metalness: 0.12 });
    const dummy = new THREE.Object3D();
    const standDeck = new THREE.InstancedMesh(new THREE.BoxGeometry(22, 0.7, 8), standMaterial, standIndexes.length);
    const seats = new THREE.InstancedMesh(new THREE.BoxGeometry(20, 0.48, 1.1), seatMaterial, standIndexes.length * 4);
    const roof = new THREE.InstancedMesh(new THREE.BoxGeometry(24, 0.45, 10), roofMaterial, standIndexes.length);
    const columns = new THREE.InstancedMesh(new THREE.BoxGeometry(0.28, 7.2, 0.28), roofMaterial, standIndexes.length * 4);
    for (let n = 0; n < standIndexes.length; n++) {
      const index = standIndexes[n];
      const previous = crossSections[(index - 1 + count) % count];
      const next = crossSections[(index + 1) % count];
      const centre = mix(crossSections[index][0], crossSections[index][1], 0.5);
      const before = mix(previous[0], previous[1], 0.5);
      const after = mix(next[0], next[1], 0.5);
      const tangentX = after.x - before.x, tangentZ = after.z - before.z;
      const tangentLength = Math.hypot(tangentX, tangentZ) || 1;
      const tx = tangentX / tangentLength, tz = tangentZ / tangentLength;
      // The outer rail is stored first. Stand backs face away from the circuit.
      const outward = crossSections[index][0];
      let ox = outward.x - centre.x, oz = outward.z - centre.z;
      const outwardLength = Math.hypot(ox, oz) || 1;
      ox /= outwardLength; oz /= outwardLength;
      const px = outward.x + ox * 23, pz = outward.z + oz * 23;
      const yaw = Math.atan2(-tz, tx);
      dummy.rotation.set(0, yaw, 0);
      dummy.position.set(px, 0.45, pz);
      dummy.updateMatrix();
      standDeck.setMatrixAt(n, dummy.matrix);
      dummy.rotation.set(0, yaw, 0);
      for (let tier = 0; tier < 4; tier++) {
        // Seats step upward and backward beneath the canopy.
        dummy.position.set(px - ox * (1.8 + tier * 1.25), 1.05 + tier * 0.72, pz - oz * (1.8 + tier * 1.25));
        dummy.updateMatrix();
        seats.setMatrixAt(n * 4 + tier, dummy.matrix);
      }
      dummy.position.set(px - ox * 3.2, 7.0, pz - oz * 3.2);
      dummy.updateMatrix();
      roof.setMatrixAt(n, dummy.matrix);
      for (let corner = 0; corner < 4; corner++) {
        const along = corner < 2 ? -9.5 : 9.5;
        const depth = corner % 2 ? 3.7 : -3.7;
        const localX = Math.cos(yaw) * along + Math.sin(yaw) * depth;
        const localZ = -Math.sin(yaw) * along + Math.cos(yaw) * depth;
        dummy.position.set(px + localX, 3.55, pz + localZ);
        dummy.updateMatrix();
        columns.setMatrixAt(n * 4 + corner, dummy.matrix);
      }
    }
    for (const mesh of [standDeck, seats, roof, columns]) {
      mesh.instanceMatrix.needsUpdate = true;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);
    }
  }

  // A proper two-row checkered start/finish stripe across the replay gate.
  const forward: Vec2 = { x: track.gate.forward[0], z: -track.gate.forward[1] };
  const stripeGeometry = new THREE.BufferGeometry();
  const stripePositions: number[] = [];
  const stripeIndices: number[] = [];
  const gateWidth = length(gateA, gateB);
  const tileCount = Math.max(8, Math.min(24, Math.round(gateWidth / 1.2)));
  const tileDepth = 0.42;
  for (let row = 0; row < 2; row++) for (let col = 0; col < tileCount; col++) {
    const u0 = col / tileCount, u1 = (col + 1) / tileCount;
    const d0 = (row - 1) * tileDepth, d1 = d0 + tileDepth;
    const corners = [
      { x: gateA.x + (gateB.x - gateA.x) * u0 + forward.x * d0, z: gateA.z + (gateB.z - gateA.z) * u0 + forward.z * d0 },
      { x: gateA.x + (gateB.x - gateA.x) * u1 + forward.x * d0, z: gateA.z + (gateB.z - gateA.z) * u1 + forward.z * d0 },
      { x: gateA.x + (gateB.x - gateA.x) * u0 + forward.x * d1, z: gateA.z + (gateB.z - gateA.z) * u0 + forward.z * d1 },
      { x: gateA.x + (gateB.x - gateA.x) * u1 + forward.x * d1, z: gateA.z + (gateB.z - gateA.z) * u1 + forward.z * d1 },
    ];
    const base = stripePositions.length / 3;
    corners.forEach(point => stripePositions.push(point.x, 0.012, point.z));
    const materialIndex = (row + col) % 2;
    const offset = stripeIndices.length;
    stripeIndices.push(base, base + 1, base + 2, base + 1, base + 3, base + 2);
    stripeGeometry.addGroup(offset, 6, materialIndex);
  }
  stripeGeometry.setAttribute("position", new THREE.Float32BufferAttribute(stripePositions, 3));
  stripeGeometry.setIndex(stripeIndices);
  stripeGeometry.computeVertexNormals();
  const startStripe = new THREE.Mesh(stripeGeometry, [
    new THREE.MeshStandardMaterial({ color: 0x202321, roughness: 0.8, side: THREE.DoubleSide }),
    new THREE.MeshStandardMaterial({ color: 0xf1eee4, roughness: 0.8, side: THREE.DoubleSide }),
  ]);
  group.add(startStripe);

  // Overhead black start gantry, with a small emissive wordmark facing the
  // approach. Posts sit just outside the rails so the racing surface remains clear.
  const travelLength = Math.hypot(forward.x, forward.z) || 1;
  const fx = forward.x / travelLength, fz = forward.z / travelLength;
  const lateralLength = gateWidth || 1;
  const sideX = (gateB.x - gateA.x) / lateralLength, sideZ = (gateB.z - gateA.z) / lateralLength;
  const leftX = gateA.x - sideX * 2.0, leftZ = gateA.z - sideZ * 2.0;
  const rightX = gateB.x + sideX * 2.0, rightZ = gateB.z + sideZ * 2.0;
  const gantryMaterial = new THREE.MeshStandardMaterial({ color: 0x181b1a, roughness: 0.62, metalness: 0.26 });
  const postGeometry = new THREE.BoxGeometry(0.38, 8.6, 0.42);
  for (const point of [{ x: leftX, z: leftZ }, { x: rightX, z: rightZ }]) {
    const post = new THREE.Mesh(postGeometry, gantryMaterial);
    post.position.set(point.x, 4.3, point.z);
    post.castShadow = true;
    group.add(post);
  }
  const beam = new THREE.Mesh(new THREE.BoxGeometry(gateWidth + 4.1, 0.62, 0.55), gantryMaterial);
  const mid = mix({ x: leftX, z: leftZ }, { x: rightX, z: rightZ }, 0.5);
  beam.position.set(mid.x, 8.25, mid.z);
  beam.rotation.y = Math.atan2(-(rightZ - leftZ), rightX - leftX);
  beam.castShadow = true;
  group.add(beam);
  const brandPanel = new THREE.Mesh(new THREE.BoxGeometry(Math.min(8, gateWidth * 0.72), 0.92, 0.16), gantryMaterial);
  brandPanel.position.set(mid.x, 7.7, mid.z);
  brandPanel.rotation.y = Math.atan2(-(rightZ - leftZ), rightX - leftX);
  group.add(brandPanel);
  const panelMaterial = new THREE.MeshBasicMaterial({ transparent: true, side: THREE.DoubleSide });
  const panel = new THREE.Mesh(new THREE.PlaneGeometry(Math.min(7.7, gateWidth * 0.68), 0.78), panelMaterial);
  panel.position.set(mid.x - fx * 0.1, 7.7, mid.z - fz * 0.1);
  panel.rotation.y = Math.atan2(-fx, -fz);
  if (typeof document !== "undefined") {
    const labelCanvas = document.createElement("canvas");
    labelCanvas.width = 1024; labelCanvas.height = 128;
    const context = labelCanvas.getContext("2d");
    if (context) {
      context.clearRect(0, 0, 1024, 128);
      context.font = "italic 800 92px Georgia, serif";
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillStyle = "#bd3026";
      context.fillText("Opti", 405, 66);
      context.fillStyle = "#f2eee4";
      context.fillText("Line", 625, 66);
      const labelTexture = new THREE.CanvasTexture(labelCanvas);
      labelTexture.colorSpace = THREE.SRGBColorSpace;
      panelMaterial.map = labelTexture;
      panelMaterial.needsUpdate = true;
    }
  }
  group.add(panel);

  return group;
}
