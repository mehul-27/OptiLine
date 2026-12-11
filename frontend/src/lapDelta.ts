import type { Frame } from "./ReplayPlayer";

type Passage = { distance: number; time: number; previousDistance: number; previousTime: number };

export function firstPassages(frames: Frame[]): Passage[] {
  const passages: Passage[] = [{ distance: 0, time: 0, previousDistance: 0, previousTime: 0 }];
  for (let index = 1; index < frames.length; index += 1) {
    const [time, , , , , , , distance] = frames[index];
    if (distance <= passages[passages.length - 1].distance) continue;
    const previous = frames[index - 1];
    passages.push({ distance, time, previousDistance: previous[7], previousTime: previous[0] });
  }
  return passages;
}

export function passageTime(passages: Passage[], distance: number): number {
  distance = Math.max(0, Math.min(distance, passages[passages.length - 1].distance));
  let low = 0;
  let high = passages.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (passages[middle].distance < distance) low = middle + 1;
    else high = middle;
  }
  const sample = passages[low];
  if (low === 0) return sample.time;
  const fraction = (distance - sample.previousDistance) / (sample.distance - sample.previousDistance);
  return sample.previousTime + fraction * (sample.time - sample.previousTime);
}

export function deltaAtSharedDistance(a: Passage[], b: Passage[], progressA: number, progressB: number): number {
  const distance = Math.max(0, Math.min(progressA, progressB, a[a.length - 1].distance, b[b.length - 1].distance));
  return passageTime(b, distance) - passageTime(a, distance);
}
