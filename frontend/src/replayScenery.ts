import * as THREE from "three";

type Vec2 = { x: number; z: number };
const mix = (a: Vec2, b: Vec2, t: number): Vec2 => ({ x: a.x + (b.x - a.x) * t, z: a.z + (b.z - a.z) * t });

function distanceToSegment(point: Vec2, a: Vec2, b: Vec2): number {
  const dx = b.x - a.x, dz = b.z - a.z;
  const denom = dx * dx + dz * dz || 1;
  const t = Math.max(0, Math.min(1, ((point.x - a.x) * dx + (point.z - a.z) * dz) / denom));
  return Math.hypot(point.x - (a.x + dx * t), point.z - (a.z + dz * t));
}

/** Add lightweight tree clusters around a replay circuit, with generous track clearance. */
export function addScenery(group: THREE.Group, sections: [Vec2, Vec2][]): void {
  const count = sections.length;
  if (count < 3) return;

  const centres = sections.map(([a, b]) => mix(a, b, 0.5));
  const rand = (() => {
    let seed = 0x6d2b79f5;
    return () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0x100000000;
    };
  })();
  const treePoints: { x: number; z: number; scale: number; yaw: number; tint: THREE.Color }[] = [];
  const stride = Math.max(4, Math.floor(count / 48));

  // Sample both rails; every candidate is checked against every track segment,
  // which keeps woods out of tight hairpin interiors and nearby parallel straights.
  for (let side = 0; side < 2; side++) {
    for (let index = Math.floor(stride * 0.45); index < count; index += stride) {
      const section = sections[index];
      const edge = section[side];
      const centre = centres[index];
      let dx = edge.x - centre.x, dz = edge.z - centre.z;
      const normalLength = Math.hypot(dx, dz) || 1;
      dx /= normalLength; dz /= normalLength;
      const clusterX = edge.x + dx * (64 + rand() * 54);
      const clusterZ = edge.z + dz * (64 + rand() * 54);
      const treesInCluster = 3 + Math.floor(rand() * 4);
      for (let tree = 0; tree < treesInCluster; tree++) {
        const angle = rand() * Math.PI * 2;
        const radius = rand() * 13;
        const x = clusterX + Math.cos(angle) * radius;
        const z = clusterZ + Math.sin(angle) * radius;
        let nearestTrack = Infinity;
        for (let segment = 0; segment < count; segment++) {
          nearestTrack = Math.min(nearestTrack, distanceToSegment({ x, z }, centres[segment], centres[(segment + 1) % count]));
          if (nearestTrack < 30) break;
        }
        if (nearestTrack < 30) continue;
        const tint = new THREE.Color().setHSL(0.27 + rand() * 0.065, 0.23 + rand() * 0.12, 0.22 + rand() * 0.12);
        treePoints.push({ x, z, scale: 0.78 + rand() * 0.58, yaw: rand() * Math.PI * 2, tint });
      }
    }
  }
  if (!treePoints.length) return;

  const trunkMaterial = new THREE.MeshStandardMaterial({ color: 0x594734, roughness: 1 });
  const canopyMaterial = new THREE.MeshStandardMaterial({ color: 0x587151, roughness: 1, flatShading: true });
  const shadowMaterial = new THREE.MeshBasicMaterial({ color: 0x252c27, transparent: true, opacity: 0.22, depthWrite: false, side: THREE.DoubleSide });
  const trunks = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.28, 0.42, 2.7, 6), trunkMaterial, treePoints.length);
  const lowerCanopy = new THREE.InstancedMesh(new THREE.ConeGeometry(2.5, 4.2, 6), canopyMaterial, treePoints.length);
  const upperCanopy = new THREE.InstancedMesh(new THREE.ConeGeometry(1.8, 3.5, 6), canopyMaterial, treePoints.length);
  const shadows = new THREE.InstancedMesh(new THREE.CircleGeometry(2.15, 7), shadowMaterial, treePoints.length);
  const dummy = new THREE.Object3D();

  treePoints.forEach((tree, index) => {
    const y = -0.24;
    dummy.rotation.set(0, tree.yaw, 0);
    dummy.scale.setScalar(tree.scale);
    dummy.position.set(tree.x, y + 1.35 * tree.scale, tree.z);
    dummy.updateMatrix();
    trunks.setMatrixAt(index, dummy.matrix);
    dummy.position.set(tree.x, y + 3.0 * tree.scale, tree.z);
    dummy.updateMatrix();
    lowerCanopy.setMatrixAt(index, dummy.matrix);
    dummy.position.set(tree.x, y + 5.1 * tree.scale, tree.z);
    dummy.updateMatrix();
    upperCanopy.setMatrixAt(index, dummy.matrix);
    dummy.rotation.set(-Math.PI / 2, 0, tree.yaw);
    dummy.scale.set(tree.scale, tree.scale * 0.78, 1);
    dummy.position.set(tree.x, y + 0.012, tree.z);
    dummy.updateMatrix();
    shadows.setMatrixAt(index, dummy.matrix);
    trunks.setColorAt(index, new THREE.Color().setHSL(0.085, 0.28, 0.25 + tree.scale * 0.025));
    lowerCanopy.setColorAt(index, tree.tint);
    upperCanopy.setColorAt(index, tree.tint.clone().offsetHSL(0.015, 0.01, 0.045));
  });

  for (const mesh of [shadows, trunks, lowerCanopy, upperCanopy]) {
    mesh.instanceMatrix.needsUpdate = true;
    mesh.castShadow = mesh !== shadows;
    mesh.receiveShadow = true;
    group.add(mesh);
  }
}
