export const LINE_STRATEGIES = {
  centreline: "Centreline",
  "wide-entry": "Wide entry",
  "late-apex": "Late apex",
} as const;

export type LineStrategy = keyof typeof LINE_STRATEGIES;

export function isLineStrategy(value: unknown): value is LineStrategy {
  return typeof value === "string" && Object.hasOwn(LINE_STRATEGIES, value);
}
