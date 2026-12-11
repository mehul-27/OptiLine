import { validateCornerMemory, validateDriverTuning, type CornerMemory, type DriverTuning } from "./driverTraining";
import { isLineStrategy, type LineStrategy } from "./lineStrategies";

export type DriverProfile = {
  id: string;
  name: string;
  tuning: DriverTuning | null;
  lineStrategy?: LineStrategy;
  memories: Record<string, CornerMemory>;
};

export type DriverRoster = {
  selectedId: string;
  profiles: DriverProfile[];
};

export const DRIVER_NAME_LIMIT = 32;
const rosterKey = "optiline.drivers.v2";
const legacyCars = {
  "mazda-mx5-2024-sport": "Miata driver",
  "red-bull-rb19-2023": "RB19 driver",
};

function savedTuning(value: unknown): DriverTuning | null {
  try {
    return validateDriverTuning(value as DriverTuning);
  } catch {
    return null;
  }
}

function savedProfile(value: unknown): DriverProfile | null {
  if (!value || typeof value !== "object") return null;
  const profile = value as Partial<DriverProfile>;
  if (typeof profile.id !== "string" || !profile.id || typeof profile.name !== "string" || !profile.name.trim()) return null;
  const memories: DriverProfile["memories"] = {};
  if (profile.memories && typeof profile.memories === "object") {
    for (const [key, memory] of Object.entries(profile.memories)) {
      try {
        if (key.startsWith("[")) memories[key] = validateCornerMemory(memory);
      } catch {
        // Other track memories remain available if one entry is invalid.
      }
    }
  }
  return {
    id: profile.id,
    name: profile.name.trim().slice(0, DRIVER_NAME_LIMIT),
    tuning: savedTuning(profile.tuning),
    lineStrategy: isLineStrategy(profile.lineStrategy) ? profile.lineStrategy : undefined,
    memories,
  };
}

export function loadDriverRoster(): DriverRoster {
  try {
    const stored = localStorage.getItem(rosterKey);
    if (stored !== null) {
      const saved = JSON.parse(stored) as Partial<DriverRoster> | null;
      const profiles = Array.isArray(saved?.profiles)
        ? saved.profiles.map(savedProfile).filter((profile) => profile !== null)
        : [];
      if (profiles.length) {
        const selected = profiles.find((profile) => profile.id === saved?.selectedId) ?? profiles[0];
        return { profiles, selectedId: selected.id };
      }
    }
  } catch {
    // A previous saved roster may be missing or unreadable.
  }

  const profiles: DriverProfile[] = [];
  try {
    for (const [carId, name] of Object.entries(legacyCars)) {
      const previous = localStorage.getItem(`optiline.driver.v1.${carId}`);
      if (previous === null) continue;
      const tuning = savedTuning(JSON.parse(previous));
      if (tuning) profiles.push({ id: carId, name, tuning, memories: {} });
    }
  } catch {
    // Local storage is optional for running the simulator.
  }
  if (!profiles.length) profiles.push({ id: "my-driver", name: "My driver", tuning: null, lineStrategy: "smooth-arc", memories: {} });
  return { profiles, selectedId: profiles[0].id };
}

export function saveDriverRoster(roster: DriverRoster) {
  try {
    localStorage.setItem(rosterKey, JSON.stringify(roster));
  } catch {
    // The current session still works when private mode or quotas block storage.
  }
}
