import { useEffect, useRef, useState, type FormEvent } from "react";
import { ReplayPlayer, type Replay, type Run } from "./ReplayPlayer";
import { formatSpeed } from "./speed";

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
const downforceOptions = [{ area: 0, label: "Off" }, { area: 1.4, label: "Low" }, { area: 2.8, label: "High" }];
const dragSetups = { standard: "Standard drag", low_drag: "Low drag" } as const;
const gearSetups = { short: "Short", long: "Long" } as const;
type DragSetup = keyof typeof dragSetups;
type GearSetup = keyof typeof gearSetups;
const fixtureUrl = `${import.meta.env.BASE_URL}sandbox/silverstone.json`;

function SetupControls({ run, cap, drag, grip, downforce, gearing, onCap, onDrag, onGrip, onDownforce, onGearing, disabled }: {
  run: "A" | "B";
  cap: number;
  drag: DragSetup;
  grip: number;
  downforce: number;
  gearing: GearSetup;
  onCap: (value: number) => void;
  onDrag: (value: DragSetup) => void;
  onGrip: (value: number) => void;
  onDownforce: (value: number) => void;
  onGearing: (value: GearSetup) => void;
  disabled: boolean;
}) {
  return (
    <fieldset className={`setup-controls${run === "B" ? " alternate" : ""}`} disabled={disabled}>
      <legend>Run {run}</legend>
      <label>Speed cap
        <select value={cap} onChange={(event) => onCap(Number(event.target.value))}>
          {caps.map((value) => <option key={value} value={value}>{formatSpeed(value)}</option>)}
        </select>
      </label>
      <label>Drag preset
        <select value={drag} aria-describedby="drag-help" onChange={(event) => onDrag(event.target.value as DragSetup)}>
          {Object.entries(dragSetups).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
        </select>
      </label>
      <label>Tyre grip
        <select value={grip} aria-describedby="grip-help" onChange={(event) => onGrip(Number(event.target.value))}>
          {gripOptions.map((value) => <option key={value} value={value}>{value.toFixed(2)}</option>)}
        </select>
      </label>
      <label>Downforce
        <select value={downforce} aria-describedby="downforce-help" onChange={(event) => onDownforce(Number(event.target.value))}>
          {downforceOptions.map(({ area, label }) => <option key={area} value={area}>{label}</option>)}
        </select>
      </label>
      <label>Gearing
        <select value={gearing} aria-describedby="gearing-help" onChange={(event) => onGearing(event.target.value as GearSetup)}>
          {Object.entries(gearSetups).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
        </select>
      </label>
    </fieldset>
  );
}

function metrics(run: Run) {
  const peakSpeedMps = Math.max(...run.frames.map((frame) => frame[4]));
  const peakDownforceN = Math.max(...run.frames.map((frame) => frame[11] ?? 0));
  let brakeTime = 0;
  let gripLimitTime = 0;
  let peakGripUnderBraking = 0;
  const targetSpeedMps = 80 / 3.6;
  let timeToTarget = run.frames[0][4] >= targetSpeedMps ? 0 : null;
  let shifts = 0;
  for (let index = 1; index < run.frames.length; index += 1) {
    const frame = run.frames[index];
    const previous = run.frames[index - 1];
    const sampleDuration = frame[0] - previous[0];
    const gripUsed = frame[8] ?? 0;
    if (timeToTarget === null && frame[4] >= targetSpeedMps) {
      timeToTarget = previous[0] + sampleDuration * (targetSpeedMps - previous[4]) / (frame[4] - previous[4]);
    }
    if (frame[20] !== previous[20]) shifts += 1;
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
    ? `${run.lapTime.toFixed(3)}\u00a0s`
    : run.outcome === "off_track" ? "Off track" : "Time limit";
  return { peakSpeedMps, peakDownforceN, brakeTime, capThrottle, gripLimitTime, peakGripUnderBraking, result, timeToTarget, shifts };
}

function setupLabel(drag: DragSetup, grip: number, downforce: number, gearing: GearSetup): string {
  const aero = downforceOptions.find(({ area }) => area === downforce)?.label ?? "Custom";
  return `${gearSetups[gearing]} gears · ${dragSetups[drag]} · Grip ${grip.toFixed(2)} · Downforce ${aero.toLowerCase()}`;
}

export function Sandbox() {
  const [capA, setCapA] = useState(32);
  const [capB, setCapB] = useState(32);
  const [gripA, setGripA] = useState(0.7);
  const [gripB, setGripB] = useState(0.7);
  const [downforceA, setDownforceA] = useState(2.8);
  const [downforceB, setDownforceB] = useState(2.8);
  const [gearingA, setGearingA] = useState<GearSetup>("short");
  const [gearingB, setGearingB] = useState<GearSetup>("long");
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
        const a = { ...data.runs[0], label: `A · ${formatSpeed(capA)}`, setupLabel: setupLabel(setupA, gripA, downforceA, gearingA) };
        const b = { ...data.runs[1], label: `B · ${formatSpeed(capB)}`, setupLabel: setupLabel(setupB, gripB, downforceB, gearingB) };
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
        downforceAreas: [downforceA, downforceB],
        fourWheel: true,
        gearSetupIds: [gearingA, gearingB],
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
        <div className="session-meta"><span>Model <strong>Four-wheel dynamics</strong></span><span>Controller <strong>Grip-aware centreline</strong></span></div>
      </div>
      <form className="sandbox-controls" onSubmit={simulate}>
        <div className="setup-hints">
          <p id="drag-help"><strong>Drag</strong> Low drag cuts air resistance, so the car needs less throttle to hold speed.</p>
          <p id="grip-help"><strong>Tyre grip</strong> Higher grip lets the car brake harder and carry more speed through corners.</p>
          <p id="downforce-help"><strong>Downforce</strong> Air presses the car into the track. The effect gets stronger at speed and gives the tyres more grip.</p>
          <p id="gearing-help"><strong>Gearing</strong> Short gears give the wheels more torque at the same engine RPM and reach shift points at lower speeds.</p>
        </div>
        <SetupControls run="A" cap={capA} drag={setupA} grip={gripA} downforce={downforceA} gearing={gearingA}
          onCap={setCapA} onDrag={setSetupA} onGrip={setGripA} onDownforce={setDownforceA} onGearing={setGearingA} disabled={progress !== null} />
        <SetupControls run="B" cap={capB} drag={setupB} grip={gripB} downforce={downforceB} gearing={gearingB}
          onCap={setCapB} onDrag={setSetupB} onGrip={setGripB} onDownforce={setDownforceB} onGearing={setGearingB} disabled={progress !== null} />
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
            const { peakSpeedMps, peakDownforceN, brakeTime, capThrottle, gripLimitTime, peakGripUnderBraking, result: lapResult, timeToTarget, shifts } = metrics(run);
            const otherTime = result.runs[1 - index].lapTime;
            const gap = run.lapTime !== null && otherTime !== null ? run.lapTime - otherTime : null;
            return (
              <section className={`result-card ${index === 1 ? "alternate" : ""}`} key={run.label}>
                <header className="result-heading">
                  <div><h2>{run.label}</h2><p>{run.setupLabel}</p></div>
                  {gap !== null && <span className="result-gap">{Math.abs(gap) < 0.0005 ? "Tied" : gap < 0 ? "Fastest lap" : `+${gap.toFixed(3)}\u00a0s`}</span>}
                </header>
                <dl>
                  <div><dt>Lap result</dt><dd>{lapResult}</dd></div>
                  <div><dt>Peak speed</dt><dd>{formatSpeed(peakSpeedMps)}</dd></div>
                  <div><dt>Brake ≥ 5%</dt><dd>{brakeTime.toFixed(1)}&nbsp;s</dd></div>
                  <div><dt>At-cap throttle</dt><dd>{capThrottle === null ? "—" : `${capThrottle.toFixed(1)}%`}</dd></div>
                  <div><dt>Peak grip under braking</dt><dd>{brakeTime > 0 ? `${(peakGripUnderBraking * 100).toFixed(1)}%` : "—"}</dd></div>
                  <div><dt>Grip used ≥ 95%</dt><dd>{gripLimitTime.toFixed(1)}&nbsp;s</dd></div>
                  <div><dt>Peak downforce</dt><dd>{(peakDownforceN / 1000).toFixed(2)}&nbsp;kN</dd></div>
                  <div><dt>First 80 km/h</dt><dd>{timeToTarget === null ? "—" : `${timeToTarget.toFixed(2)}\u00a0s`}</dd></div>
                  <div><dt>Gear changes</dt><dd>{shifts}</dd></div>
                </dl>
              </section>
            );
          })}
        </div>
        <ReplayPlayer key={result.id} replay={result.replay} run={result.runs[0]} comparison={result.runs[1]} />
      </> : progress === null && !error && (
        <div className="load-state"><p>Change one setting between runs to see what it does to your lap.</p></div>
      )}
      <footer className="page-footer">OptiLine simulation <span>Seed 230000 · 0.1 s timestep</span></footer>
    </main>
  );
}
