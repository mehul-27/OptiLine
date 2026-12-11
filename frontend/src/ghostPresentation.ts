import type { Frame } from "./ReplayPlayer";

export function comparisonPresentation(primary: Frame, secondary: Frame | undefined, focus: "a" | "b") {
  const distance = secondary
    ? Math.hypot(primary[1] - secondary[1], primary[2] - secondary[2])
    : Number.POSITIVE_INFINITY;
  return {
    // Mark both cars when their bodies may overlap in projection. Their models
    // always remain at the sampled physics coordinates.
    showMarkers: distance < 8,
    primaryPosition: [primary[1], 0, -primary[2]] as const,
    secondaryPosition: secondary ? [secondary[1], 0, -secondary[2]] as const : undefined,
    ghost: secondary ? focus === "a" ? "b" as const : "a" as const : undefined,
  };
}
