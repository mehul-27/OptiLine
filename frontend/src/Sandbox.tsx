import { useEffect, useRef, useState, type FormEvent } from "react";
import { ReplayPlayer, type Replay, type Run } from "./ReplayPlayer";

type Fixture = {
  schemaVersion: number;
  trackId: string;
  seed: number;
  dtS: number;
  track: Replay["track"];
  baselinePath: { samples: { s: number }[] };
};
type WorkerReply =
  | { type: "progress"; index: 0 | 1; fraction: number }
  | { type: "result"; runs: [Run, Run] }
  | { type: "error"; message: string };
type Task = { worker: Worker; request: AbortController };
type Comparison = { replay: Replay; runs: [Run, Run]; id: number };

const caps = [12, 16, 20, 24, 28, 32];
const gripOptions = [0.4, 0.55, 0.7, 0.85, 1, 1.2];
const dragSetups = { standard: "Standard drag", low_drag: "Low drag" } as const;
type DragSetup = keyof typeof dragSetups;
const fixtureUrl = `${import.meta.env.BASE_URL}sandbox/silverstone.json`;

function metrics(run: Run) {
  const peakSpeed = Math.max(...run.frames.map((frame) => frame[4])) * 3.6;
  let brakeTime = 0;
  let gripLimitTime = 0;
  let peakGripUnderBraking = 0;
  for (let index = 1; index < run.frames.length; index += 1) {
    const frame = run.frames[index];
    const sampleDuration = frame[0] - run.frames[index - 1][0];
    const gripUsed = frame[8] ?? 0;
    if (frame[6] >= 0.05) {
      brakeTime += sampleDuration;
      peakGripUnderBraking = Math.max(peakGripUnderBraking, gripUsed);
    }
    if (gripUsed >= 0.95) gripLimitTime += sampleDuration;
  }
  const atCap = run.frames.filter((frame) => frame[4] >= run.speedCapMps - 0.005);
  const capThrottle = atCap.length
    ? 100 * atCap.reduce((sum, frame) => sum + frame[5], 0) / atCap.length
    : null;
  const result = run.lapTime !== null
    ? `${run.lapTime.toFixed(3)} s`
    : run.outcome === "off_track" ? "Off track" : "Time limit";
  return { peakSpeed, brakeTime, capThrottle, gripLimitTime, peakGripUnderBraking, result };
}

export function Sandbox() {
  const [capA, setCapA] = useState(32);
  const [capB, setCapB] = useState(32);
  const [gripA, setGripA] = useState(0.55);
  const [gripB, setGripB] = useState(1);
  const [setupA, setSetupA] = useState<DragSetup>("standard");
  const [setupB, setSetupB] = useState<DragSetup>("standard");
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Comparison | null>(null);
  const sequence = useRef(0);
  const inflight = useRef<Task | null>(null);

  function endTask() {
    inflight.current?.request.abort();
    inflight.current?.worker.terminate();
    inflight.current = null;
  }

  useEffect(() => endTask, []);

  async function simulate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    endTask();
    setProgress(0);
    setError("");
    const request = new AbortController();
    try {
      const worker = new Worker(new URL("./sandbox.worker.ts", import.meta.url), { type: "module" });
      const task = { request, worker };
      inflight.current = task;
      const response = await fetch(fixtureUrl, { signal: request.signal });
      if (!response.ok) throw new Error(`Unable to load Silverstone (HTTP ${response.status})`);
      const fixture = await response.json() as Fixture;
      const lengthM = fixture.baselinePath?.samples.at(-1)?.s;
      if (fixture.schemaVersion !== 1 || fixture.trackId !== "silverstone-mapped" ||
          typeof lengthM !== "number" || !Number.isFinite(lengthM) || lengthM <= 0) {
        throw new Error("The Silverstone simulation data is unsupported.");
      }
      if (inflight.current !== task) return;
      worker.onerror = () => {
        if (inflight.current !== task) return;
        endTask();
        setError("The simulation worker stopped unexpectedly.");
        setProgress(null);
      };
      worker.onmessage = ({ data }: MessageEvent<WorkerReply>) => {
        if (inflight.current !== task) return;
        if (data.type === "progress") {
          setProgress(Math.min(1, (data.index + data.fraction) / 2));
          return;
        }
        endTask();
        setProgress(null);
        if (data.type === "error") {
          setError(data.message);
          return;
        }
        const a = { ...data.runs[0], label: `A · ${capA} m/s`, setupLabel: `${dragSetups[setupA]} · μ ${gripA.toFixed(2)}` };
        const b = { ...data.runs[1], label: `B · ${capB} m/s`, setupLabel: `${dragSetups[setupB]} · μ ${gripB.toFixed(2)}` };
        setResult({
          id: ++sequence.current,
          runs: [a, b],
          replay: {
            schemaVersion: 1, name: "Silverstone", trackId: fixture.trackId,
            seed: fixture.seed, dt: fixture.dtS, lengthM, track: fixture.track,
            runs: { a, b },
          },
        });
      };
      worker.postMessage({
        type: "simulate", fixture, caps: [capA, capB],
        setupIds: [setupA, setupB], grips: [gripA, gripB],
      });
    } catch (reason) {
      if (request.signal.aborted) return;
      endTask();
      setProgress(null);
      setError(reason instanceof Error ? reason.message : "Unable to run the simulation.");
    }
  }

  return (
    <main className="shell">
      <div className="masthead">
        <div>
          <div className="eyebrow"><span className="checker" aria-hidden="true" /> Silverstone test session</div>
          <h1>Live <em>Sandbox.</em></h1>
        </div>
        <div className="session-meta"><span>Model <strong>Dynamic bicycle</strong></span><span>Controller <strong>Grip-aware centreline</strong></span></div>
      </div>
      <form className="selectors sandbox-controls" onSubmit={simulate}>
        <label>Run A speed cap
          <select value={capA} disabled={progress !== null} onChange={(event) => setCapA(Number(event.target.value))}>
            {caps.map((cap) => <option key={cap} value={cap}>{cap} m/s</option>)}
          </select>
        </label>
        <label>Run A drag preset
          <select value={setupA} disabled={progress !== null} onChange={(event) => setSetupA(event.target.value as DragSetup)}>
            {Object.entries(dragSetups).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </label>
        <label>Run A tyre grip
          <select value={gripA} disabled={progress !== null} onChange={(event) => setGripA(Number(event.target.value))}>
            {gripOptions.map((grip) => <option key={grip} value={grip}>μ {grip.toFixed(2)}</option>)}
          </select>
        </label>
        <label>Run B speed cap
          <select value={capB} disabled={progress !== null} onChange={(event) => setCapB(Number(event.target.value))}>
            {caps.map((cap) => <option key={cap} value={cap}>{cap} m/s</option>)}
          </select>
        </label>
        <label>Run B drag preset
          <select value={setupB} disabled={progress !== null} onChange={(event) => setSetupB(event.target.value as DragSetup)}>
            {Object.entries(dragSetups).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </label>
        <label>Run B tyre grip
          <select value={gripB} disabled={progress !== null} onChange={(event) => setGripB(Number(event.target.value))}>
            {gripOptions.map((grip) => <option key={grip} value={grip}>μ {grip.toFixed(2)}</option>)}
          </select>
        </label>
        <div className="sandbox-actions">
          <button className="run-button" type="submit" disabled={progress !== null}>Run comparison</button>
          {progress !== null && <button type="button" className="cancel-run" onClick={() => { endTask(); setProgress(null); }}>Cancel</button>}
        </div>
      </form>
      {progress !== null && <div className="simulation-progress" role="status">
        <span>Simulating both laps in this browser</span>
        <progress aria-label="Simulation progress" max="1" value={progress} />
      </div>}
      {error && <p className="simulation-error" role="alert">{error}</p>}
      {result ? <>
        <div className="comparison-results" aria-label="Lap comparison results">
          {result.runs.map((run, index) => {
            const { peakSpeed, brakeTime, capThrottle, gripLimitTime, peakGripUnderBraking, result: lapResult } = metrics(run);
            return (
              <section className={`result-card ${index === 1 ? "alternate" : ""}`} key={run.label}>
                <h2>{run.label} <span>{run.setupLabel}</span></h2>
                <dl>
                  <div><dt>Lap result</dt><dd>{lapResult}</dd></div>
                  <div><dt>Peak speed</dt><dd>{peakSpeed.toFixed(1)} km/h</dd></div>
                  <div><dt>Brake command ≥ 5%</dt><dd>{brakeTime.toFixed(1)} s</dd></div>
                  <div><dt>At-cap throttle</dt><dd>{capThrottle === null ? "—" : `${capThrottle.toFixed(1)}%`}</dd></div>
                  <div><dt>Peak grip under braking</dt><dd>{brakeTime > 0 ? `${(peakGripUnderBraking * 100).toFixed(1)}%` : "—"}</dd></div>
                  <div><dt>Grip used ≥ 95%</dt><dd>{gripLimitTime.toFixed(1)} s</dd></div>
                </dl>
              </section>
            );
          })}
        </div>
        <ReplayPlayer key={result.id} replay={result.replay} run={result.runs[0]} comparison={result.runs[1]} />
      </> : progress === null && !error && (
        <div className="load-state"><p>Choose tyre grip, speed caps, and drag presets for the same Silverstone start.</p></div>
      )}
      <footer className="page-footer">OptiLine simulation <span>Seed 230000 · 0.1 s timestep</span></footer>
    </main>
  );
}
