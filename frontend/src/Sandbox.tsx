import { useEffect, useRef, useState, type FormEvent } from "react";
import { ReplayPlayer, type Replay, type Run } from "./ReplayPlayer";
import { formatSpeed } from "./speed";
import { VehicleProfile, powerToWeight, type VehicleProfileData } from "./VehicleProfile";

type CarPreset = VehicleProfileData & {
  defaultGripMu?: number;
  stockGearSetupId: string;
  downforceConfig: { coefficientAreaM2: number };
  powertrainConfig: { finalDriveBySetup: Record<string, number> };
};

type Fixture = {
  schemaVersion: number;
  trackId: string;
  seed: number;
  dtS: number;
  track: Replay["track"];
  baselinePath: { samples: { s: number }[] };
  vehiclePresets?: Record<string, CarPreset>;
};
type WorkerReply =
  | { type: "progress"; index: 0 | 1; fraction: number }
  | { type: "result"; runs: [SandboxRun, SandboxRun?] }
  | { type: "error"; message: string };
type SandboxRun = Run & { massKg: number };
type SimulationResult = { replay: Replay; runs: [SandboxRun, ...SandboxRun[]]; id: number; ballastOnly: boolean };

const caps = [12, 16, 20, 24, 28, 32, ...[140, 160, 180, 200, 220, 240, 260, 280, 300, 320].map((kmh) => kmh / 3.6)];
const gripOptions = [0.4, 0.55, 0.7, 0.85, 1, 1.2];
const downforceOptions = [{ area: 0, label: "Off" }, { area: 1.4, label: "Low" }, { area: 2.8, label: "High" }];
const dragSetups = { standard: "Standard drag", low_drag: "Low drag" } as const;
const gearLabels: Record<string, string> = { short: "Short (experimental)", long: "Stock", race: "Silverstone estimate" };
type DragSetup = keyof typeof dragSetups;
const fixtureUrl = `${import.meta.env.BASE_URL}sandbox/silverstone.json`;
const defaultCarId = "mazda-mx5-2024-sport";
type RunSetup = { cap: number | null; drag: DragSetup; grip: number; downforce: number; gearing: string; ballast: number };

function aeroOptions(car: CarPreset) {
  const reference = car.downforceConfig.coefficientAreaM2;
  return reference > 0 ? [
    { area: 0, label: "Off" }, { area: reference * 0.85, label: "Reduced" },
    { area: reference, label: "Reference" }, { area: reference * 1.1, label: "Increased" },
  ] : downforceOptions;
}

function SetupControls({ run, setup, car, onChange, disabled }: {
  run: "A" | "B";
  setup: RunSetup;
  car: CarPreset;
  onChange: (value: RunSetup) => void;
  disabled: boolean;
}) {
  const { cap, drag, grip, downforce, gearing, ballast } = setup;
  const referenceGrip = car.defaultGripMu ?? 0.7;
  const carGripOptions = car.carId === "red-bull-rb19-2023"
    ? [referenceGrip, Math.round(referenceGrip * 90) / 100, Math.round(referenceGrip * 110) / 100]
    : [...gripOptions, referenceGrip];
  const availableGrip = [...new Set(carGripOptions)].sort((a, b) => a - b);
  return (
    <fieldset className={`setup-controls${run === "B" ? " alternate" : ""}`} disabled={disabled}>
      <legend>Run {run}</legend>
      <label>Speed limit
        <select value={cap ?? "vehicle"} onChange={(event) => onChange({ ...setup, cap: event.target.value === "vehicle" ? null : Number(event.target.value) })}>
          <option value="vehicle">Vehicle performance</option>
          {caps.filter((value) => value < car.dynamicVehicle.maxSpeedMps).map((value) => <option key={value} value={value}>{formatSpeed(value)}</option>)}
        </select>
      </label>
      <label>Drag preset
        <select value={drag} aria-describedby="drag-help" onChange={(event) => onChange({ ...setup, drag: event.target.value as DragSetup })}>
          {Object.entries(dragSetups).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
        </select>
      </label>
      <label>Reference tyre grip
        <select value={grip} aria-describedby="grip-help" onChange={(event) => onChange({ ...setup, grip: Number(event.target.value) })}>
          {availableGrip.map((value) => <option key={value} value={value}>{value.toFixed(2)}{value === referenceGrip ? " (reference estimate)" : ""}</option>)}
        </select>
      </label>
      <label>Downforce
        <select value={downforce} aria-describedby="downforce-help" onChange={(event) => onChange({ ...setup, downforce: Number(event.target.value) })}>
          {aeroOptions(car).map(({ area, label }) => <option key={area} value={area}>{label}</option>)}
        </select>
      </label>
      <label>Gearing
        <select value={gearing} aria-describedby="gearing-help" onChange={(event) => onChange({ ...setup, gearing: event.target.value })}>
          {Object.keys(car.powertrainConfig.finalDriveBySetup).map((id) => <option key={id} value={id}>{gearLabels[id] ?? id}</option>)}
        </select>
      </label>
      <label>Centred ballast
        <input type="range" min="0" max="150" step="5" value={ballast} aria-valuetext={`${ballast} kilograms of ballast`}
          onChange={(event) => onChange({ ...setup, ballast: event.target.valueAsNumber })} />
        <strong>{ballast}&nbsp;kg added · {Math.round(car.dynamicVehicle.massKg + ballast).toLocaleString("en-US")}&nbsp;kg total</strong>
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
  const atCap = run.manualSpeedLimit === false ? [] : run.frames.filter((frame) => frame[4] >= run.speedCapMps - 0.005);
  const capThrottle = atCap.length
    ? 100 * atCap.reduce((sum, frame) => sum + frame[5], 0) / atCap.length
    : null;
  const result = run.lapTime !== null
    ? `${run.lapTime.toFixed(3)}\u00a0s`
    : run.outcome === "off_track" ? "Off track" : "Time limit";
  return { peakSpeedMps, peakDownforceN, brakeTime, capThrottle, gripLimitTime, peakGripUnderBraking, result, timeToTarget, shifts };
}

function tuningLabel({ drag, grip, downforce, gearing }: RunSetup, car: CarPreset): string {
  const aero = aeroOptions(car).find(({ area }) => area === downforce)?.label ?? "Custom";
  return `${gearLabels[gearing] ?? gearing} gearing · ${dragSetups[drag]} · Grip ${grip.toFixed(2)} · Downforce ${aero.toLowerCase()}`;
}

function setupLabel(setup: RunSetup, car: CarPreset): string {
  return `${setup.ballast ? `+${setup.ballast} kg ballast` : "No ballast"} · ${tuningLabel(setup, car)}`;
}

function speedLimitLabel(cap: RunSetup["cap"]): string {
  return cap === null ? "Vehicle performance" : `${formatSpeed(cap)} limit`;
}

function SetupSummary({ run, setup, car }: { run: "A" | "B"; setup: RunSetup; car: CarPreset }) {
  const mass = car.dynamicVehicle.massKg + setup.ballast;
  return (
    <div className={`setup-summary${run === "B" ? " alternate" : ""}`}>
      <h2>Run {run} <span>{setup.ballast === 0 ? "No ballast" : `+${setup.ballast} kg ballast`}</span></h2>
      <p><strong>{Math.round(mass).toLocaleString("en-US")}&nbsp;kg</strong> <span>{powerToWeight(car.peakPowerKw, mass)}</span></p>
      <small>{speedLimitLabel(setup.cap)} · {tuningLabel(setup, car)}</small>
    </div>
  );
}

export function Sandbox() {
  const [fixture, setFixture] = useState<Fixture | null>(null);
  const [loadError, setLoadError] = useState("");
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [advanced, setAdvanced] = useState(false);
  const [carId, setCarId] = useState(defaultCarId);
  const [runMode, setRunMode] = useState<"single" | "compare">("compare");
  const [draftA, setDraftA] = useState<RunSetup | null>(null);
  const [draftB, setDraftB] = useState<RunSetup | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [result, setResult] = useState<SimulationResult | null>(null);
  const sequence = useRef(0);
  const inflight = useRef<Worker | null>(null);
  const car = fixture?.vehiclePresets?.[carId];
  const baseSetup: RunSetup = { cap: null, drag: "standard", grip: car?.defaultGripMu ?? 0.7,
    downforce: car?.downforceConfig.coefficientAreaM2 ?? 0, gearing: car?.stockGearSetupId ?? "long", ballast: 0 };
  const setupA = draftA ?? baseSetup;
  const setupB = draftB ?? { ...baseSetup, ballast: carId === defaultCarId ? 75 : 20 };

  function chooseCar(nextCarId: string) {
    setCarId(nextCarId);
    setDraftA(null);
    setDraftB(null);
    setResult(null);
    setError("");
  }

  function endTask() {
    inflight.current?.terminate();
    inflight.current = null;
  }

  useEffect(() => endTask, []);
  useEffect(() => {
    const request = new AbortController();
    fetch(fixtureUrl, { signal: request.signal }).then(async (response) => {
      if (!response.ok) throw new Error(`Unable to load Silverstone (HTTP ${response.status})`);
      const data = await response.json() as Fixture;
      const length = data.baselinePath?.samples.at(-1)?.s;
      const preset = data.vehiclePresets?.[defaultCarId];
      if (data.schemaVersion !== 1 || data.trackId !== "silverstone-mapped" ||
          typeof length !== "number" || !Number.isFinite(length) || length <= 0 ||
          preset?.schemaVersion !== 1 || !Number.isFinite(preset.dynamicVehicle?.massKg) || preset.dynamicVehicle.massKg <= 0 ||
          !Number.isFinite(preset.dynamicVehicle.maxSpeedMps) || preset.dynamicVehicle.maxSpeedMps < 12) {
        throw new Error("The Silverstone vehicle data is unsupported.");
      }
      if (!request.signal.aborted) setFixture(data);
    }).catch((reason: unknown) => {
      if (!request.signal.aborted) setLoadError(reason instanceof Error ? reason.message : "Unable to load vehicle data.");
    });
    return () => request.abort();
  }, [loadAttempt]);

  function simulate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const lengthM = fixture?.baselinePath.samples.at(-1)?.s;
    if (!fixture || !car || !lengthM) return;
    endTask();
    setProgress(0);
    setError("");
    try {
      const worker = new Worker(new URL("./sandbox.worker.ts", import.meta.url), { type: "module" });
      inflight.current = worker;
      worker.onerror = () => {
        if (inflight.current !== worker) return;
        endTask();
        setError("The simulation worker stopped unexpectedly.");
        setProgress(null);
      };
      worker.onmessage = ({ data }: MessageEvent<WorkerReply>) => {
        if (inflight.current !== worker) return;
        if (data.type === "progress") {
          setProgress(Math.min(1, runMode === "single" ? data.fraction : (data.index + data.fraction) / 2));
          return;
        }
        endTask();
        setProgress(null);
        if (data.type === "error") {
          setError(data.message);
          return;
        }
        const a = { ...data.runs[0], label: `${runMode === "compare" ? "A · " : ""}${speedLimitLabel(setupA.cap)}`, setupLabel: setupLabel(setupA, car), manualSpeedLimit: setupA.cap !== null, tyreModel: { config: car.gripConfig, referenceGrip: setupA.grip } };
        const b = data.runs[1] && { ...data.runs[1], label: `B · ${speedLimitLabel(setupB.cap)}`, setupLabel: setupLabel(setupB, car), manualSpeedLimit: setupB.cap !== null, tyreModel: { config: car.gripConfig, referenceGrip: setupB.grip } };
        setResult({
          id: ++sequence.current,
          runs: b ? [a, b] : [a],
          ballastOnly: Boolean(b) && setupA.ballast !== setupB.ballast && setupA.cap === setupB.cap && setupA.drag === setupB.drag &&
            setupA.grip === setupB.grip && setupA.downforce === setupB.downforce && setupA.gearing === setupB.gearing,
          replay: {
            schemaVersion: 1, name: "Silverstone", trackId: fixture.trackId,
            seed: fixture.seed, dt: fixture.dtS, lengthM, track: fixture.track,
            runs: b ? { a, b } : { a },
          },
        });
      };
      worker.postMessage({
        type: "simulate", fixture, caps: [setupA.cap ?? car.dynamicVehicle.maxSpeedMps, setupB.cap ?? car.dynamicVehicle.maxSpeedMps],
        setupIds: [setupA.drag, setupB.drag], grips: [setupA.grip, setupB.grip],
        downforceAreas: [setupA.downforce, setupB.downforce],
        fourWheel: true,
        gearSetupIds: [setupA.gearing, setupB.gearing],
        carId, ballastKg: [setupA.ballast, setupB.ballast], runCount: runMode === "single" ? 1 : 2,
      });
    } catch (reason) {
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
      {car ? <VehicleProfile car={car} selection={<label className="vehicle-chooser">Car
        <select value={carId} onChange={(event) => chooseCar(event.target.value)} disabled={progress !== null}>
          {Object.entries(fixture?.vehiclePresets ?? {}).map(([id, preset]) => <option value={id} key={id}>{preset.name}</option>)}
        </select>
      </label>} /> : <div className="load-state vehicle-loading" role={loadError ? "alert" : "status"}>
        <p>{loadError || "Loading the Silverstone car…"}</p>
        {loadError && <button type="button" onClick={() => { setLoadError(""); setLoadAttempt(loadAttempt + 1); }}>Try again</button>}
      </div>}
      {car && <form className={`sandbox-controls${runMode === "single" ? " single" : ""}`} onSubmit={simulate}>
        <div className="sandbox-options">
        <div className="view-modes" role="group" aria-label="Setup view">
          <button type="button" aria-pressed={!advanced} onClick={() => setAdvanced(false)}>Simple</button>
          <button type="button" aria-pressed={advanced} onClick={() => setAdvanced(true)}>Advanced</button>
        </div>
        <div className="view-modes run-modes" role="group" aria-label="Simulation mode">
          <button type="button" disabled={progress !== null} aria-pressed={runMode === "single"} onClick={() => setRunMode("single")}>Single lap</button>
          <button type="button" disabled={progress !== null} aria-pressed={runMode === "compare"} onClick={() => setRunMode("compare")}>Compare runs</button>
        </div>
        </div>
        {advanced ? <>
        <div className="setup-hints">
          <p id="drag-help"><strong>Drag</strong> Low drag is an experiment with less air resistance and lower throttle at steady speed.</p>
          <p id="grip-help"><strong>Tyre grip</strong> This sets grip at the reference tyre load. As a tyre takes more load, it gains less grip per extra kilogram.</p>
          <p id="downforce-help"><strong>Downforce</strong> Air presses the car into the track. The effect gets stronger at speed and gives the tyres more grip.</p>
          <p id="gearing-help"><strong>Gearing</strong> Short gears give the wheels more torque at the same engine RPM and reach shift points at lower speeds.</p>
        </div>
        <SetupControls run="A" setup={setupA} car={car} onChange={setDraftA} disabled={progress !== null} />
        {runMode === "compare" && <SetupControls run="B" setup={setupB} car={car} onChange={setDraftB} disabled={progress !== null} />}
        </> : <>
          <SetupSummary run="A" setup={setupA} car={car} />
          {runMode === "compare" && <SetupSummary run="B" setup={setupB} car={car} />}
        </>}
        <div className="sandbox-actions">
          <button className="run-button" type="submit" disabled={progress !== null}>{runMode === "single" ? "Run lap" : "Run comparison"}</button>
          {progress !== null && <button type="button" className="cancel-run" onClick={() => { endTask(); setProgress(null); }}>Cancel</button>}
        </div>
      </form>}
      {progress !== null && <div className="simulation-progress" role="status">
        <span>{runMode === "single" ? "Simulating one lap in this browser" : "Simulating both laps in this browser"}</span>
        <progress aria-label="Simulation progress" max="1" value={progress} />
      </div>}
      {error && <p className="simulation-error" role="alert">{error}</p>}
      {result && car ? <>
        {result.ballastOnly && <p className="comparison-note">Same car and setup. Only ballast differs.</p>}
        <div className={`comparison-results${result.runs.length === 1 ? " single" : ""}`} aria-label={result.runs.length === 1 ? "Lap results" : "Lap comparison results"}>
          {result.runs.map((run, index) => {
            const { peakSpeedMps, peakDownforceN, brakeTime, capThrottle, gripLimitTime, peakGripUnderBraking, result: lapResult, timeToTarget, shifts } = metrics(run);
            const otherTime = result.runs[1 - index]?.lapTime ?? null;
            const gap = run.lapTime !== null && otherTime !== null ? run.lapTime - otherTime : null;
            return (
              <section className={`result-card ${index === 1 ? "alternate" : ""}`} key={run.label}>
                <header className="result-heading">
                  <div><h2>{run.label}</h2><p>{run.setupLabel}</p></div>
                  {gap !== null && <span className="result-gap">{Math.abs(gap) < 0.0005 ? "Tied" : gap < 0 ? "Fastest lap" : `+${gap.toFixed(3)}\u00a0s`}</span>}
                </header>
                <dl>
                  <div><dt>Lap result</dt><dd>{lapResult}</dd></div>
                  <div><dt>Running mass</dt><dd>{Math.round(run.massKg).toLocaleString("en-US")}&nbsp;kg</dd></div>
                  <div><dt>Power to weight</dt><dd>{powerToWeight(car.peakPowerKw, run.massKg)}</dd></div>
                  <div><dt>Peak speed</dt><dd>{formatSpeed(peakSpeedMps)}</dd></div>
                  <div><dt>Brake ≥ 5%</dt><dd>{brakeTime.toFixed(1)}&nbsp;s</dd></div>
                  {timeToTarget === 0
                    ? <div><dt>Replay start speed</dt><dd>{formatSpeed(run.frames[0][4])}</dd></div>
                    : <div><dt>Time to 80 km/h</dt><dd>{timeToTarget === null ? "—" : `${timeToTarget.toFixed(2)}\u00a0s`}</dd></div>}
                  {advanced && <>
                  {run.manualSpeedLimit !== false && <div><dt>At-limit throttle</dt><dd>{capThrottle === null ? "—" : `${capThrottle.toFixed(1)}%`}</dd></div>}
                  <div><dt>Peak grip under braking</dt><dd>{brakeTime > 0 ? `${(peakGripUnderBraking * 100).toFixed(1)}%` : "—"}</dd></div>
                  <div><dt>Grip used ≥ 95%</dt><dd>{gripLimitTime.toFixed(1)}&nbsp;s</dd></div>
                  <div><dt>Peak downforce</dt><dd>{(peakDownforceN / 1000).toFixed(2)}&nbsp;kN</dd></div>
                  <div><dt>Gear changes</dt><dd>{shifts}</dd></div>
                  <div><dt>Kinetic energy at 100 km/h</dt><dd>{Math.round(0.5 * run.massKg * (100 / 3.6) ** 2 / 1000)}&nbsp;kJ</dd></div>
                  </>}
                </dl>
              </section>
            );
          })}
        </div>
        <ReplayPlayer key={result.id} replay={result.replay} run={result.runs[0]} comparison={result.runs[1]} compact={!advanced} />
      </> : null}
      <footer className="page-footer">OptiLine simulation <span>Seed 230000 · 0.1 s timestep</span></footer>
    </main>
  );
}
