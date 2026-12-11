export const LINE_STRATEGIES = {
  centreline: "Centreline",
  "wide-entry": "Wide entry",
  "late-apex": "Late apex",
  "smooth-arc": "Smooth arc",
  "short-line": "Short line",
  "early-apex": "Early apex",
  adaptive: "Adaptive mix",
} as const;

export type LineStrategy = keyof typeof LINE_STRATEGIES;

export const LINE_HELP: Record<LineStrategy, string> = {
  centreline: "Use the middle of the road as a reference for comparing other lines.",
  "smooth-arc": "Ease steering changes through linked turns and carry speed along a continuous arc.",
  "wide-entry": "Use the outside on approach to open the bend. Let the next turn guide the exit.",
  "late-apex": "Aim for the inside later to unwind the steering sooner on exit.",
  "short-line": "Trade a tighter radius for less distance through a bend.",
  "early-apex": "Reach the inside sooner. Watch for a wider exit that could compromise the next turn.",
  adaptive: "Use the corner choices saved for this car and track. Untrained sections start with a smooth arc.",
};

export function isLineStrategy(value: unknown): value is LineStrategy {
  return typeof value === "string" && Object.hasOwn(LINE_STRATEGIES, value);
}
