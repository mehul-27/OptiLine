export function formatSpeed(speedMps: number): string {
  return `${(speedMps * 3.6).toFixed(1)}\u00a0km/h`;
}
