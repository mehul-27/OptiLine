import { simulateBaselineCaps, type SandboxFixture, type SandboxRun } from "./sandboxSimulation";

interface SimulateRequest {
  type: "simulate";
  fixture: SandboxFixture;
  caps: [number, number];
  setupIds?: [string, string];
  grips?: [number, number];
  downforceAreas?: [number, number];
  fourWheel?: boolean;
}

type WorkerResponse =
  | { type: "progress"; index: 0 | 1; fraction: number }
  | { type: "result"; runs: [SandboxRun, SandboxRun] }
  | { type: "error"; message: string };

self.onmessage = async (event: MessageEvent<SimulateRequest>) => {
  const request = event.data;
  if (request?.type !== "simulate") return;

  try {
    const runs = await simulateBaselineCaps(request.fixture, request.caps, (progress) => {
      self.postMessage({ type: "progress", ...progress } satisfies WorkerResponse);
    }, request.setupIds, request.grips, request.downforceAreas, request.fourWheel);
    self.postMessage({ type: "result", runs } satisfies WorkerResponse);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Simulation failed";
    self.postMessage({ type: "error", message } satisfies WorkerResponse);
  }
};
