import { simulateBaselineCaps, type SandboxFixture, type SandboxRun } from "./sandboxSimulation";
import type { GearSetupId } from "./sandboxPowertrain";
import type { LineStrategy } from "./lineStrategies";
import {
  trainDriver,
  validateDriverTuning,
  validateCornerMemory,
  type DriverTrainingSetup,
  type DriverTrainingMode,
  type CornerMemory,
  type DriverTuning,
  type DriverTuningKey,
  type DriverTrialSummary,
  type LineTrainingOptions,
} from "./driverTraining";

export interface SandboxWorkerRequest {
  type: "simulate" | "train";
  fixture: SandboxFixture;
  caps: [number, number];
  setupIds?: [string, string];
  grips?: [number, number];
  downforceAreas?: [number, number];
  fourWheel?: boolean;
  gearSetupIds?: [GearSetupId, GearSetupId];
  carId?: string;
  ballastKg?: [number, number];
  runCount?: 1 | 2;
  driverTuning?: [DriverTuning?, DriverTuning?];
  driverCornerMemory?: [CornerMemory?, CornerMemory?];
  lineStrategies?: [LineStrategy?, LineStrategy?];
  training?: {
    mode: DriverTrainingMode;
    settings: DriverTuning;
    cornerMemory: CornerMemory;
    adjustable: DriverTuningKey[];
    budget: number;
    lineOptions?: LineTrainingOptions;
  };
}

export type SandboxWorkerResponse =
  | { type: "progress"; index: 0 | 1; fraction: number }
  | { type: "result"; runs: [SandboxRun, SandboxRun?] }
  | { type: "training-progress"; completed: number; total: number; trial: DriverTrialSummary }
  | { type: "training-result"; baseline: SandboxRun; best: SandboxRun; settings: DriverTuning; cornerMemory: CornerMemory; lineStrategy: LineStrategy; trials: DriverTrialSummary[] }
  | { type: "error"; message: string };

function trainingSetup(request: SandboxWorkerRequest, carId: string): DriverTrainingSetup {
  const car = request.fixture.vehiclePresets?.[carId];
  return {
    speedCapMps: request.caps[0],
    setupId: request.setupIds?.[0] ?? "standard",
    grip: request.grips?.[0] ?? car?.defaultGripMu ?? 0.7,
    downforceAreaM2: request.downforceAreas?.[0] ?? car?.downforceConfig.coefficientAreaM2 ?? 0,
    gearSetupId: request.gearSetupIds?.[0] ?? car?.stockGearSetupId ?? "long",
    ballastKg: request.ballastKg?.[0] ?? 0,
  };
}

self.onmessage = async (event: MessageEvent<SandboxWorkerRequest>) => {
  const request = event.data;
  if (request?.type !== "simulate" && request?.type !== "train") return;

  try {
    if (request.type === "train") {
      if (!request.carId || !request.training) throw new Error("Training requires a selected vehicle and driver settings");
      const result = await trainDriver(
        request.fixture,
        request.carId,
        trainingSetup(request, request.carId),
        request.training.settings,
        request.training.adjustable,
        request.training.budget,
        (progress) => {
          self.postMessage({
            type: "training-progress",
            ...progress,
          } satisfies SandboxWorkerResponse);
        },
        request.training.mode,
        request.training.cornerMemory,
        request.training.lineOptions,
      );
      self.postMessage({
        type: "training-result",
        baseline: result.baseline.run,
        best: result.best.run,
        settings: result.best.settings,
        cornerMemory: result.cornerMemory,
        lineStrategy: result.best.lineStrategy,
        trials: result.trials,
      } satisfies SandboxWorkerResponse);
      return;
    }
    const [first, second] = request.driverTuning ?? [];
    const [firstMemory, secondMemory] = request.driverCornerMemory ?? [];
    const runs = await simulateBaselineCaps(request.fixture, request.caps, (progress) => {
      self.postMessage({ type: "progress", ...progress } satisfies SandboxWorkerResponse);
    }, request.setupIds, request.grips, request.downforceAreas, request.fourWheel, request.gearSetupIds, request.carId, request.ballastKg, request.runCount ?? 2,
    [first && validateDriverTuning(first), second && validateDriverTuning(second)],
    [firstMemory && validateCornerMemory(firstMemory), secondMemory && validateCornerMemory(secondMemory)],
    request.lineStrategies);
    self.postMessage({ type: "result", runs } satisfies SandboxWorkerResponse);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Simulation failed";
    self.postMessage({ type: "error", message } satisfies SandboxWorkerResponse);
  }
};
