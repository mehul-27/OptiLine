import type { Frame } from "./ReplayPlayer";

export type CameraMode = "Chase" | "Trackside" | "Drone";
type Vec = [number, number, number];

export function cameraPose(mode: CameraMode, frame: Frame, frames: Frame[], orbit: number, zoom: number) {
  const [, x, y, heading, speed, , , distance] = frame;
  const forward = Math.cos(heading), north = Math.sin(heading);
  let position: Vec;
  let target: Vec;
  let fov: number;
  if (mode === "Trackside") {
    // Select a fixed camera by distance. Deriving cuts from progress makes
    // scrubbing, pausing and playing backwards produce the same shot.
    const at = Math.floor(Math.max(0, distance) / 100) * 100 + 65;
    let lo = 0, hi = frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid][7] < at) lo = mid + 1;
      else hi = mid;
    }
    const anchor = frames[lo];
    const theta = anchor[3];
    position = [anchor[1] - Math.sin(theta) * 14, 6.5, -anchor[2] - Math.cos(theta) * 14];
    target = [x + forward * 2, 0.55, -y - north * 2];
    const range = Math.hypot(...position.map((v, i) => v - target[i]));
    fov = Math.max(10, Math.min(65, 2 * Math.atan(7 * zoom / range) * 180 / Math.PI));
  } else {
    const drone = mode === "Drone";
    const angle = (drone ? Math.PI / 3 : heading) + orbit;
    const back = (drone ? 28 : 8.5) * zoom;
    const lead = drone ? 1.5 : 4.2 + Math.min(2, speed / 40);
    position = [x - Math.cos(angle) * back, (drone ? 36 : 3.9) * zoom, -y + Math.sin(angle) * back];
    target = [x + forward * lead, 0.4, -y - north * lead];
    fov = drone ? 42 : 51;
  }
  return { position, target, fov };
}
