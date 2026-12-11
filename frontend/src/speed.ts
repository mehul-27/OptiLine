export function formatSpeed(speedMps: number): string {
  return `${(speedMps * 3.6).toFixed(1)}\u00a0km/h`;
}

/** Format an elapsed lap time as minutes, seconds, and milliseconds. */
export function formatLapTime(timeS: number): string {
  const totalMilliseconds = Math.max(0, Math.round(timeS * 1000));
  const minutes = Math.floor(totalMilliseconds / 60_000);
  const seconds = Math.floor(totalMilliseconds / 1000) % 60;
  const milliseconds = totalMilliseconds % 1000;
  return `${minutes}:${String(seconds).padStart(2, "0")}.${String(milliseconds).padStart(3, "0")}`;
}
