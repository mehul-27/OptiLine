import { deriveCornerWindows, simulateBaselineCaps, type SandboxFixture, type SandboxRun } from "./sandboxSimulation.ts";
import { LINE_STRATEGIES, type LineStrategy } from "./lineStrategies.ts";

export type DriverTuning = {
  /** Share of estimated tyre capacity used in the speed planner, from 0.25 to 0.8. */
  gripUse: number;
  /** Distance ahead used to plan speed and braking, in metres. */
  brakingPreviewM: number;
  /** Time ahead used by the steering controller, in seconds. */
  steeringPreviewS: number;
};

export type DriverTuningKey = keyof DriverTuning;

export type CornerSpeedMargin = {
  cornerId: string;
  cornerName: string;
  centerM: number;
  halfWidthM: number;
  speedScale: number;
  saturated?: boolean;
  paused?: boolean;
};

export type CornerMemory = CornerSpeedMargin[];

export type DriverTrainingSetup = {
  speedCapMps: number;
  setupId: string;
  grip: number;
  downforceAreaM2: number;
  gearSetupId: string;
  ballastKg: number;
};

type DriverTrial = {
  settings: DriverTuning;
  lineStrategy: LineStrategy;
  effectiveLineStrategy: LineStrategy;
  run: SandboxRun;
  completedLap: boolean;
  lapTimeS: number | null;
  progressM: number;
};

export type DriverTrialSummary = Omit<DriverTrial, "run"> & {
  outcome: SandboxRun["outcome"];
  incident?: SandboxRun["incident"];
  cornerMemory: CornerMemory;
  learnedCornerMemory: CornerMemory;
  learningEvent?: { kind: "caution_added" | "target_increased" | "target_reduced"; cornerId: string; cornerName: string; speedScale: number };
};

export type DriverTrainingProgress = {
  completed: number;
  total: number;
  trial: DriverTrialSummary;
};

export type DriverTrainingMode = "tune" | "learn" | "line";
export type LineTrainingOptions = {
  strategy: LineStrategy;
  memories?: Partial<Record<LineStrategy, CornerMemory>>;
};

export function validateCornerMemory(memory: CornerMemory): CornerMemory {
  if (!Array.isArray(memory) || memory.length > 80) throw new Error("Corner memory must contain at most 80 learned corners");
  const ids = new Set<string>();
  for (const margin of memory) {
    if (!margin || typeof margin.cornerId !== "string" || margin.cornerId.length > 48 || ids.has(margin.cornerId)
      || typeof margin.cornerName !== "string" || margin.cornerName.length > 48
      || !Number.isFinite(margin.centerM) || margin.centerM < 0
      || !Number.isFinite(margin.halfWidthM) || margin.halfWidthM < 15 || margin.halfWidthM > 140
      || !Number.isFinite(margin.speedScale) || margin.speedScale < 0.55 || margin.speedScale > 1.12
      || (margin.saturated !== undefined && typeof margin.saturated !== "boolean")
      || (margin.paused !== undefined && typeof margin.paused !== "boolean")) {
      throw new Error("Corner memory contains an invalid learned speed margin");
    }
    ids.add(margin.cornerId);
  }
  return memory.map((margin) => ({ ...margin }));
}

export const DRIVER_LIMITS = {
  gripUse: { min: 0.25, max: 0.8, step: 0.01, searchStep: 0.05 },
  brakingPreviewM: { min: 20, max: 120, step: 1, searchStep: 30 },
  steeringPreviewS: { min: 0.5, max: 1.6, step: 0.01, searchStep: 0.15 },
} satisfies Record<DriverTuningKey, { min: number; max: number; step: number; searchStep: number }>;
const DRIVER_KEYS = Object.keys(DRIVER_LIMITS) as DriverTuningKey[];

export function validateDriverTuning(settings: DriverTuning): DriverTuning {
  for (const key of DRIVER_KEYS) {
    const value = settings?.[key];
    const { min, max } = DRIVER_LIMITS[key];
    if (!Number.isFinite(value) || value < min || value > max) {
      throw new Error(`Driver setting ${key} must be between ${min} and ${max}`);
    }
  }
  return { ...settings };
}

function snapToStep(key: DriverTuningKey, value: number): number {
  const { min, max, step } = DRIVER_LIMITS[key];
  const snapped = Number((Math.round(value / step) * step).toFixed(2));
  return Math.max(min, Math.min(max, snapped));
}

function trialFor(settings: DriverTuning, run: SandboxRun, lineStrategy: LineStrategy): DriverTrial {
  const distance = run.frames.at(-1)?.[7] ?? 0;
  return {
    settings,
    lineStrategy,
    effectiveLineStrategy: run.lineStrategy ?? "centreline",
    run,
    completedLap: run.outcome === "lap_complete" && run.lapTime !== null,
    lapTimeS: run.lapTime,
    progressM: distance,
  };
}

function isBetter(candidate: DriverTrial, incumbent: DriverTrial): boolean {
  if (candidate.completedLap !== incumbent.completedLap) return candidate.completedLap;
  if (candidate.completedLap && incumbent.completedLap) {
    return (candidate.lapTimeS ?? Infinity) < (incumbent.lapTimeS ?? Infinity);
  }
  return candidate.progressM > incumbent.progressM;
}

function tuningKey(settings: DriverTuning): string {
  return `${settings.gripUse.toFixed(3)}|${settings.brakingPreviewM.toFixed(1)}|${settings.steeringPreviewS.toFixed(3)}`;
}

function summarizeTrial({ run, ...summary }: DriverTrial): Omit<DriverTrialSummary, "cornerMemory" | "learnedCornerMemory"> {
  return { ...summary, outcome: run.outcome, incident: run.incident };
}

function updateCornerMemory(
  fixture: SandboxFixture,
  trial: DriverTrial,
  memory: CornerMemory,
): { memory: CornerMemory; event?: DriverTrialSummary["learningEvent"] } {
  const trackLength = fixture.baselinePath.samples.at(-1)?.s ?? 0;
  const windows = deriveCornerWindows(fixture.baselinePath.samples, trackLength)
    .sort((a, b) => b.peakCurvature - a.peakCurvature);
  const updated = validateCornerMemory(memory);
  if (trial.run.outcome === "off_track" && trial.run.incident) {
    const incident = trial.run.incident;
    const window = windows.find((candidate) => candidate.cornerId === incident.cornerId)
      ?? { ...incident, centerM: Math.round(incident.distanceM / 10) * 10, halfWidthM: 45 };
    const existing = updated.findIndex((item) => item.cornerId === window.cornerId);
    const previous = existing >= 0 ? updated[existing] : undefined;
    if (previous && previous.speedScale <= 0.55) return { memory: updated };
    const speedScale = Math.max(0.55, Number(((previous?.speedScale ?? 1) - 0.08).toFixed(2)));
    const margin: CornerSpeedMargin = {
      cornerId: window.cornerId,
      cornerName: window.cornerName,
      centerM: window.centerM,
      halfWidthM: window.halfWidthM,
      speedScale,
      saturated: speedScale <= 0.55,
      paused: true,
    };
    if (existing >= 0) updated[existing] = margin;
    else updated.push(margin);
    return {
      memory: updated,
      event: {
        kind: previous ? "target_reduced" : "caution_added",
        cornerId: window.cornerId,
        cornerName: window.cornerName,
        speedScale,
      },
    };
  }

  if (trial.run.outcome !== "lap_complete") return { memory: updated };
  const untestedCorner = windows.find((window) => !updated.some((margin) => margin.cornerId === window.cornerId));
  const candidateWindow = untestedCorner ?? updated
    .filter((margin) => !margin.saturated && !margin.paused && margin.speedScale < 1.12)
    .sort((a, b) => a.speedScale - b.speedScale)[0]
    ?? updated.filter((margin) => !margin.saturated && margin.speedScale < 1.12)
      .sort((a, b) => a.speedScale - b.speedScale)[0];
  if (candidateWindow) {
    const window = windows.find((candidate) => candidate.cornerId === candidateWindow.cornerId)
      ?? candidateWindow;
    const existing = updated.findIndex((item) => item.cornerId === window.cornerId);
    const previous = existing >= 0 ? updated[existing] : undefined;
    const currentScale = previous?.speedScale ?? 1;
    const speedScale = Math.min(1.12, Number((currentScale + 0.03).toFixed(2)));
    const margin: CornerSpeedMargin = {
      cornerId: window.cornerId,
      cornerName: window.cornerName,
      centerM: window.centerM,
      halfWidthM: window.halfWidthM,
      speedScale,
      saturated: speedScale >= 1.12,
      paused: false,
    };
    if (existing >= 0) updated[existing] = margin;
    else updated.push(margin);
    return {
      memory: updated,
      event: { kind: "target_increased", cornerId: window.cornerId, cornerName: window.cornerName, speedScale },
    };
  }
  return { memory: updated };
}

export async function trainDriver(
  fixture: SandboxFixture,
  carId: string,
  setup: DriverTrainingSetup,
  initialSettings: DriverTuning,
  adjustable: DriverTuningKey[],
  budget: number,
  onTrial: (progress: DriverTrainingProgress) => void,
  mode: DriverTrainingMode = "tune",
  initialCornerMemory: CornerMemory = [],
  lineOptions: LineTrainingOptions = { strategy: "centreline" },
): Promise<{ baseline: DriverTrial; best: DriverTrial; trials: DriverTrialSummary[]; cornerMemory: CornerMemory }> {
  if (!Number.isInteger(budget) || budget < 2 || budget > 24) {
    throw new Error("Training budget must be from 2 to 24 laps, including the baseline");
  }
  if ((mode === "tune" && adjustable.length === 0) || new Set(adjustable).size !== adjustable.length
    || adjustable.some((key) => !Object.hasOwn(DRIVER_LIMITS, key))) {
    throw new Error("Choose at least one valid driver setting to train");
  }
  initialSettings = validateDriverTuning(initialSettings);
  let cornerMemory = validateCornerMemory(initialCornerMemory);

  async function evaluate(settings: DriverTuning, memory: CornerMemory, lineStrategy = lineOptions.strategy): Promise<DriverTrial> {
    const [run] = await simulateBaselineCaps(
      fixture,
      [setup.speedCapMps, setup.speedCapMps],
      () => {},
      [setup.setupId, setup.setupId],
      [setup.grip, setup.grip],
      [setup.downforceAreaM2, setup.downforceAreaM2],
      true,
      [setup.gearSetupId, setup.gearSetupId],
      carId,
      [setup.ballastKg, setup.ballastKg],
      1,
      [settings],
      [memory],
      [lineStrategy],
    );
    return trialFor(settings, run, lineStrategy);
  }

  const baseline = await evaluate(initialSettings, cornerMemory);
  const alternativeLines = (Object.keys(LINE_STRATEGIES) as LineStrategy[]).filter((line) => line !== lineOptions.strategy);
  const total = mode === "line" ? Math.min(budget, alternativeLines.length + 1) : budget;
  const baselineSummary: DriverTrialSummary = {
    ...summarizeTrial(baseline),
    cornerMemory: validateCornerMemory(cornerMemory),
    learnedCornerMemory: validateCornerMemory(cornerMemory),
  };
  const trials = [baselineSummary];
  let best = baseline;
  let bestCornerMemory = validateCornerMemory(cornerMemory);
  if (mode === "learn") {
    const adaptation = updateCornerMemory(fixture, baseline, cornerMemory);
    cornerMemory = adaptation.memory;
    trials[0] = {
      ...baselineSummary,
      learnedCornerMemory: validateCornerMemory(cornerMemory),
      ...(adaptation.event ? { learningEvent: adaptation.event } : {}),
    };
  }
  onTrial({ completed: 1, total, trial: trials[0] });

  if (mode === "line") {
    for (const line of alternativeLines.slice(0, total - 1)) {
      const memory = validateCornerMemory(lineOptions.memories?.[line] ?? []);
      const trial = await evaluate(initialSettings, memory, line);
      const summary = { ...summarizeTrial(trial), cornerMemory: memory, learnedCornerMemory: memory };
      trials.push(summary);
      if (isBetter(trial, best)) {
        best = trial;
        bestCornerMemory = memory;
      }
      onTrial({ completed: trials.length, total, trial: summary });
    }
    return { baseline, best, trials, cornerMemory: bestCornerMemory };
  }

  const dimensions = DRIVER_KEYS.filter((key) => adjustable.includes(key));
  const seen = new Set([tuningKey(initialSettings)]);
  let round = 0;
  while (trials.length < total) {
    if (mode === "learn") {
      const memoryUsed = validateCornerMemory(cornerMemory);
      const nextSettings = best.settings;
      const trial = await evaluate(nextSettings, cornerMemory);
      const adaptation = updateCornerMemory(fixture, trial, cornerMemory);
      cornerMemory = adaptation.memory;
      const summary: DriverTrialSummary = {
        ...summarizeTrial(trial),
        cornerMemory: memoryUsed,
        learnedCornerMemory: validateCornerMemory(cornerMemory),
        ...(adaptation.event ? { learningEvent: adaptation.event } : {}),
      };
      trials.push(summary);
      if (isBetter(trial, best)) {
        best = trial;
        bestCornerMemory = memoryUsed;
      }
      onTrial({ completed: trials.length, total, trial: summary });
      if (!adaptation.event) break;
      continue;
    }
    let producedCandidate = false;
    for (const dimension of dimensions) {
      const anchor = best.settings;
      const { searchStep, step } = DRIVER_LIMITS[dimension];
      const delta = Math.max(step, searchStep / (2 ** round));
      for (const direction of [-1, 1]) {
        if (trials.length >= total) break;
        const proposal = { ...anchor, [dimension]: snapToStep(dimension, anchor[dimension] + direction * delta) };
        const key = tuningKey(proposal);
        if (seen.has(key)) continue;
        seen.add(key);
        producedCandidate = true;
        const trial = await evaluate(proposal, cornerMemory);
        const summary: DriverTrialSummary = {
          ...summarizeTrial(trial),
          cornerMemory: validateCornerMemory(cornerMemory),
          learnedCornerMemory: validateCornerMemory(cornerMemory),
        };
        trials.push(summary);
        if (isBetter(trial, best)) best = trial;
        onTrial({ completed: trials.length, total, trial: summary });
      }
    }
    if (!producedCandidate && dimensions.every((key) => DRIVER_LIMITS[key].searchStep / (2 ** round) <= DRIVER_LIMITS[key].step)) break;
    round += 1;
  }

  return {
    baseline,
    best,
    trials,
    cornerMemory: validateCornerMemory(bestCornerMemory),
  };
}
