import { simulateBaselineCaps, type SandboxFixture, type SandboxRun } from "./sandboxSimulation.ts";

export type DriverTuning = {
  /** Share of estimated tyre capacity used in the speed planner, from 0.25 to 0.8. */
  gripUse: number;
  /** Distance ahead used to plan speed and braking, in metres. */
  brakingPreviewM: number;
  /** Time ahead used by the steering controller, in seconds. */
  steeringPreviewS: number;
};

export type DriverTuningKey = keyof DriverTuning;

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
  run: SandboxRun;
  completedLap: boolean;
  lapTimeS: number | null;
  progressM: number;
};

export type DriverTrialSummary = Omit<DriverTrial, "run"> & { outcome: SandboxRun["outcome"] };

export type DriverTrainingProgress = {
  completed: number;
  total: number;
  trial: DriverTrialSummary;
};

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

function trialFor(settings: DriverTuning, run: SandboxRun): DriverTrial {
  const distance = run.frames.at(-1)?.[7] ?? 0;
  return {
    settings,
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

function summarizeTrial({ run, ...summary }: DriverTrial): DriverTrialSummary {
  return { ...summary, outcome: run.outcome };
}

export async function trainDriver(
  fixture: SandboxFixture,
  carId: string,
  setup: DriverTrainingSetup,
  initialSettings: DriverTuning,
  adjustable: DriverTuningKey[],
  budget: number,
  onTrial: (progress: DriverTrainingProgress) => void,
): Promise<{ baseline: DriverTrial; best: DriverTrial; trials: DriverTrialSummary[] }> {
  if (!Number.isInteger(budget) || budget < 2 || budget > 24) {
    throw new Error("Training budget must be from 2 to 24 laps, including the baseline");
  }
  if (adjustable.length === 0 || new Set(adjustable).size !== adjustable.length
    || adjustable.some((key) => !Object.hasOwn(DRIVER_LIMITS, key))) {
    throw new Error("Choose at least one valid driver setting to train");
  }
  initialSettings = validateDriverTuning(initialSettings);

  async function evaluate(settings: DriverTuning): Promise<DriverTrial> {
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
    );
    return trialFor(settings, run);
  }

  const baseline = await evaluate(initialSettings);
  const total = budget;
  const trials = [summarizeTrial(baseline)];
  let best = baseline;
  onTrial({ completed: 1, total, trial: trials[0] });

  const dimensions = DRIVER_KEYS.filter((key) => adjustable.includes(key));
  const seen = new Set([tuningKey(initialSettings)]);
  let round = 0;
  while (trials.length < total) {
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
        const trial = await evaluate(proposal);
        const summary = summarizeTrial(trial);
        trials.push(summary);
        if (isBetter(trial, best)) best = trial;
        onTrial({
          completed: trials.length,
          total,
          trial: summary,
        });
      }
    }
    if (!producedCandidate && dimensions.every((key) => DRIVER_LIMITS[key].searchStep / (2 ** round) <= DRIVER_LIMITS[key].step)) break;
    round += 1;
  }

  return { baseline, best, trials };
}
