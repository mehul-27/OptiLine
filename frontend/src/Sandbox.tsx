import { useEffect, useRef, useState, type FormEvent } from "react";
import { ReplayPlayer, type Replay, type Run } from "./ReplayPlayer";
import { formatLapTime, formatSpeed } from "./speed";
import { VehicleProfile, powerToWeight, carLabels } from "./VehicleProfile";
import { DriverLab } from "./DriverLab";
import type { CornerMemory, DriverTrainingMode, DriverTrialSummary, DriverTuning } from "./driverTraining";
import { loadDriverRoster, saveDriverRoster, type DriverProfile } from "./driverProfiles";
import { LINE_STRATEGIES, type LineStrategy } from "./lineStrategies";
import { VehicleMarker } from "./VehicleMarker";
import { CircuitBrowser } from "./CircuitBrowser";
import { buildCircuitFixture } from "./circuitFixture";
import { DEFAULT_TRACK, SANDBOX_TRACKS } from "./sandboxTracks";
import type { SandboxFixture, SandboxRun as WorkerRun, SandboxVehiclePreset as CarPreset } from "./sandboxSimulation";
import type { SandboxWorkerRequest, SandboxWorkerResponse } from "./sandbox.worker";

type Fixture = SandboxFixture;
type SandboxRun = Run & { massKg: number };
type SimulationResult = { replay: Replay; runs: [SandboxRun, ...SandboxRun[]]; id: number; ballastOnly: boolean };
type RunMode = "single" | "compare" | "driver";
type DriverSearch = { mode: DriverTrainingMode; settings: DriverTuning; adjustable: (keyof DriverTuning)[]; budget: number };
type DriverResult = { settings: DriverTuning; cornerMemory: CornerMemory; lineStrategy: LineStrategy };
type SandboxTrack = (typeof SANDBOX_TRACKS)[number];

const caps = [12, 16, 20, 24, 28, 32, ...[140, 160, 180, 200, 220, 240, 260, 280, 300, 320].map((kmh) => kmh / 3.6)];
const gripOptions = [0.4, 0.55, 0.7, 0.85, 1, 1.2];
const downforceOptions = [{ area: 0, label: "Off" }, { area: 1.4, label: "Low" }, { area: 2.8, label: "High" }];
const dragSetups = { standard: "Standard drag", low_drag: "Low drag" } as const;
const gearLabels: Record<string, string> = { stock: "Stock", short: "Short (experimental)", long: "Stock", race: "Silverstone estimate" };
type DragSetup = keyof typeof dragSetups;
const defaultCarId = "mazda-mx5-2024-sport";
type RunSetup = { cap: number | null; drag: DragSetup; grip: number; downforce: number; gearing: string; ballast: number };

function aeroOptions(car: CarPreset) {
  const reference = car.downforceConfig.coefficientAreaM2;
  return reference > 0 ? [
    { area: 0, label: "Off" }, { area: reference * 0.85, label: "Reduced" },
    { area: reference, label: "Reference" }, { area: reference * 1.1, label: "Increased" },
  ] : downforceOptions;
}

function SetupControls({ run, title = `Run ${run}`, setup, car, onChange, disabled }: {
  run: "A" | "B";
  title?: string;
  setup: RunSetup;
  car: CarPreset;
  onChange: (value: RunSetup) => void;
  disabled: boolean;
}) {
  const { cap, drag, grip, downforce, gearing, ballast } = setup;
  const referenceGrip = car.defaultGripMu ?? 0.7;
  const carGripOptions = car.downforceConfig.coefficientAreaM2 > 0
    ? [referenceGrip, Math.round(referenceGrip * 90) / 100, Math.round(referenceGrip * 110) / 100]
    : [...gripOptions, referenceGrip];
  const availableGrip = [...new Set(carGripOptions)].sort((a, b) => a - b);
  return (
    <fieldset className={`setup-controls${run === "B" ? " alternate" : ""}`} disabled={disabled}>
      <legend>{title}</legend>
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
    ? formatLapTime(run.lapTime)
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

function describeDriver(driver: DriverTuning): string {
  return `${Math.round(driver.gripUse * 100)}% grip target · ${driver.brakingPreviewM} m brake preview · ${driver.steeringPreviewS.toFixed(2)} s steering preview`;
}

function lineMemoryKey(trackId: string, carId: string, line: LineStrategy): string {
  return JSON.stringify(line === "centreline" ? [trackId, carId] : [trackId, carId, line]);
}

function SetupSummary({ run, title = `Run ${run}`, setup, car }: { run: "A" | "B"; title?: string; setup: RunSetup; car: CarPreset }) {
  const mass = car.dynamicVehicle.massKg + setup.ballast;
  return (
    <div className={`setup-summary${run === "B" ? " alternate" : ""}`}>
      <h2>{title} <span>{setup.ballast === 0 ? "No ballast" : `+${setup.ballast} kg ballast`}</span></h2>
      <p><strong>{Math.round(mass).toLocaleString("en-US")}&nbsp;kg</strong> <span>{powerToWeight(car.peakPowerKw, mass)}</span></p>
      <small>{speedLimitLabel(setup.cap)} · {tuningLabel(setup, car)}</small>
    </div>
  );
}

function DriverPicker({ label, value, profiles, onChange, disabled }: {
  label: string; value: string; profiles: DriverProfile[]; onChange: (id: string) => void; disabled: boolean;
}) {
  return (
    <label className="vehicle-chooser">{label}
      <select value={value} onChange={(event) => onChange(event.target.value)} disabled={disabled}>
        <option value="">Preset driver</option>
        {profiles.map(({ id, name }) => <option key={id} value={id}>{name}</option>)}
      </select>
    </label>
  );
}

export function Sandbox() {
  const [fixture, setFixture] = useState<Fixture | null>(null);
  const [track, setTrack] = useState<SandboxTrack>(() => {
    const requested = new URLSearchParams(window.location.search).get("track");
    return SANDBOX_TRACKS.find(item => item.id === requested) ?? DEFAULT_TRACK;
  });
  const [loadError, setLoadError] = useState("");
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [advanced, setAdvanced] = useState(false);
  const [carId, setCarId] = useState(defaultCarId);
  const [runMode, setRunMode] = useState<RunMode>("compare");
  const [draftA, setDraftA] = useState<RunSetup | null>(null);
  const [draftB, setDraftB] = useState<RunSetup | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [result, setResult] = useState<SimulationResult | null>(null);
  const [roster, setRoster] = useState(loadDriverRoster);
  const [driverIdA, setDriverIdA] = useState("");
  const [driverIdB, setDriverIdB] = useState("");
  const [driverTask, setDriverTask] = useState<"train" | "test" | null>(null);
  const [driverProgress, setDriverProgress] = useState<{ completed: number; total: number } | null>(null);
  const [trials, setTrials] = useState<DriverTrialSummary[]>([]);
  const [bestDriver, setBestDriver] = useState<DriverResult | null>(null);
  const sequence = useRef(0);
  const inflight = useRef<Worker | null>(null);
  const car = fixture?.vehiclePresets?.[carId];
  const baseSetup: RunSetup = { cap: null, drag: "standard", grip: car?.defaultGripMu ?? 0.7,
    downforce: car?.downforceConfig.coefficientAreaM2 ?? 0, gearing: car?.stockGearSetupId ?? "long", ballast: 0 };
  const setupA = draftA ?? baseSetup;
  const setupB = draftB ?? { ...baseSetup, ballast: carId === defaultCarId ? 75 : 20 };
  const driverDefaults = {
    gripUse: car?.gripPlannerReserveFraction ?? 0.4,
    brakingPreviewM: car?.speedPlannerLookaheadM ?? 20,
    steeringPreviewS: car?.steeringLookaheadTimeS ?? 1.4,
  };
  const driver = roster.profiles.find((profile) => profile.id === roster.selectedId) ?? roster.profiles[0];
  const driverSettings = driver.tuning ?? driverDefaults;
  const driverLine = driver.lineStrategy ?? "centreline";
  const memoryKey = lineMemoryKey(track.id, carId, driverLine);
  const cornerMemory = driver.memories[memoryKey] ?? [];

  useEffect(() => saveDriverRoster(roster), [roster]);

  function clearTraining() {
    setDriverProgress(null);
    setTrials([]);
    setBestDriver(null);
  }

  function editDriver(update: (profile: DriverProfile) => DriverProfile) {
    setRoster((current) => ({
      ...current,
      profiles: current.profiles.map((profile) => profile.id === driver.id ? update(profile) : profile),
    }));
  }

  function updateDriver(tuning: DriverTuning | null) {
    editDriver((profile) => ({ ...profile, tuning }));
  }

  function useTrial({ settings, cornerMemory: memory, lineStrategy }: DriverResult) {
    const key = lineMemoryKey(track.id, carId, lineStrategy);
    editDriver((profile) => ({ ...profile, tuning: settings, lineStrategy, memories: { ...profile.memories, [key]: memory } }));
  }

  function clearCornerMemory() {
    editDriver((profile) => {
      const memories = { ...profile.memories };
      delete memories[memoryKey];
      return { ...profile, memories };
    });
  }

  function selectDriver(selectedId: string) {
    setRoster((current) => ({ ...current, selectedId }));
    clearTraining();
    setResult(null);
    setError("");
  }

  function createDriver(name: string) {
    const profile: DriverProfile = { id: crypto.randomUUID(), name, tuning: null, lineStrategy: "smooth-arc", memories: {} };
    setRoster((current) => ({ profiles: [...current.profiles, profile], selectedId: profile.id }));
    clearTraining();
    setResult(null);
    setError("");
  }

  function chooseTrack(next: SandboxTrack) {
    const url = new URL(window.location.href);
    url.searchParams.set("track", next.id);
    window.history.replaceState(null, "", url);
    setTrack(next);
    setFixture(null);
    setLoadError("");
    clearTraining();
    setResult(null);
    setError("");
  }

  function chooseCar(nextCarId: string) {
    setCarId(nextCarId);
    setDraftA(null);
    setDraftB(null);
    clearTraining();
    setResult(null);
    setError("");
  }

  function endTask() {
    inflight.current?.terminate();
    inflight.current = null;
  }

  function finishTask() {
    endTask();
    setProgress(null);
    setDriverProgress(null);
    setDriverTask(null);
  }

  function chooseMode(mode: RunMode) {
    if (mode !== runMode) {
      setResult(null);
      setError("");
    }
    setRunMode(mode);
  }

  useEffect(() => endTask, []);
  useEffect(() => {
    const request = new AbortController();
    async function read<T>(file: string): Promise<T> {
      const response = await fetch(import.meta.env.BASE_URL + file, { signal: request.signal });
      if (!response.ok) throw new Error(`Unable to load ${track.name} (HTTP ${response.status})`);
      return response.json();
    }
    async function loadTrack() {
      if (track.file) return read<Fixture>(`sandbox/${track.file}`);
      const [geometry, template] = await Promise.all([
        read<Parameters<typeof buildCircuitFixture>[0]>(`circuits/${track.id}.json`),
        read<Fixture>("sandbox/silverstone.json"),
      ]);
      return buildCircuitFixture(geometry, template, { trackId: track.id });
    }
    loadTrack().then(data => {
      const length = data.baselinePath?.samples.at(-1)?.s;
      const preset = data.vehiclePresets?.[defaultCarId];
      if (data.schemaVersion !== 1 || data.trackId !== track.id ||
          typeof length !== "number" || !Number.isFinite(length) || length <= 0 ||
          preset?.schemaVersion !== 1 || !Number.isFinite(preset.dynamicVehicle?.massKg) || preset.dynamicVehicle.massKg <= 0 ||
          !Number.isFinite(preset.dynamicVehicle.maxSpeedMps) || preset.dynamicVehicle.maxSpeedMps < 12) {
        throw new Error(`The ${track.name} sandbox data is unsupported.`);
      }
      if (!request.signal.aborted) setFixture(data);
    }).catch((reason: unknown) => {
      if (!request.signal.aborted) setLoadError(reason instanceof Error ? reason.message : "Unable to load vehicle data.");
    });
    return () => request.abort();
  }, [loadAttempt, track]);

  function startRun(training?: DriverSearch) {
    const lengthM = fixture?.baselinePath.samples.at(-1)?.s;
    if (!fixture || !car || !lengthM || inflight.current) return;
    const driverLab = runMode === "driver";
    const secondSetup = driverLab ? setupA : setupB;
    const profileA = driverLab ? undefined : roster.profiles.find(({ id }) => id === driverIdA);
    const profileB = driverLab ? driver : roster.profiles.find(({ id }) => id === driverIdB);
    const tuningA = driverLab ? driverDefaults : profileA ? profileA.tuning ?? driverDefaults : undefined;
    const tuningB = profileB ? profileB.tuning ?? driverDefaults : undefined;
    const lineA = profileA?.lineStrategy ?? "centreline";
    const lineB = profileB?.lineStrategy ?? "centreline";
    const memoryA = profileA?.memories[lineMemoryKey(track.id, carId, lineA)];
    const memoryB = profileB?.memories[lineMemoryKey(track.id, carId, lineB)];
    setProgress(0);
    setError("");
    setDriverTask(training ? "train" : driverLab ? "test" : null);
    if (training) {
      clearTraining();
      setDriverProgress({ completed: 0, total: training.budget });
    }
    try {
      const worker = new Worker(new URL("./sandbox.worker.ts", import.meta.url), { type: "module" });
      inflight.current = worker;
      worker.onerror = () => {
        if (inflight.current !== worker) return;
        finishTask();
        setError("The simulation worker stopped unexpectedly.");
      };
      worker.onmessage = ({ data }: MessageEvent<SandboxWorkerResponse>) => {
        if (inflight.current !== worker) return;
        if (data.type === "progress") {
          setProgress(Math.min(1, runMode === "single" ? data.fraction : (data.index + data.fraction) / 2));
          return;
        }
        if (data.type === "training-progress") {
          setDriverProgress({ completed: data.completed, total: data.total });
          setTrials((previous) => [...previous.slice(0, data.completed - 1), data.trial]);
          return;
        }
        finishTask();
        if (data.type === "error") {
          setError(data.message);
          return;
        }
        const isTraining = data.type === "training-result";
        if (isTraining) {
          setTrials(data.trials);
          setBestDriver({ settings: data.settings, cornerMemory: data.cornerMemory, lineStrategy: data.lineStrategy });
        }
        const [first, second] = isTraining ? [data.baseline, data.best] : data.runs;
        const firstLabel = driverLab ? (isTraining ? `${driver.name} · Start` : "Preset driver")
          : `${runMode === "compare" ? "A · " : ""}${profileA?.name ?? "Preset driver"}`;
        const secondLabel = isTraining ? `${driver.name} · Best` : `B · ${profileB?.name ?? "Preset driver"}`;
        const decorate = (run: WorkerRun, setup: RunSetup, label: string, line: LineStrategy, tuning?: DriverTuning, memory?: CornerMemory): SandboxRun => {
          const details = [speedLimitLabel(setup.cap), setupLabel(setup, car)];
          if (tuning) details.splice(1, 0, describeDriver(tuning));
          const effectiveLine = run.lineStrategy ?? "centreline";
          details.push(line === effectiveLine ? LINE_STRATEGIES[line] : `${LINE_STRATEGIES[line]} · ${LINE_STRATEGIES[effectiveLine].toLowerCase()} fallback`);
          if (memory?.length) details.push(`${memory.length} learned ${memory.length === 1 ? "corner" : "corners"}`);
          return {
            ...run, label, setupLabel: details.join(" · "),
            massKg: run.massKg ?? car.dynamicVehicle.massKg + setup.ballast,
            manualSpeedLimit: setup.cap !== null,
            tyreModel: { config: car.gripConfig, referenceGrip: setup.grip },
          };
        };
        const a = decorate(first, setupA, firstLabel, isTraining ? driverLine : lineA, isTraining ? training?.settings : tuningA, isTraining ? cornerMemory : memoryA);
        const b = second && decorate(second, secondSetup, secondLabel, isTraining ? data.lineStrategy : lineB, isTraining ? data.settings : tuningB, isTraining ? data.cornerMemory : memoryB);
        setResult({
          id: ++sequence.current,
          runs: b ? [a, b] : [a],
          ballastOnly: !driverLab && profileA?.id === profileB?.id && Boolean(b) && setupA.ballast !== setupB.ballast && setupA.cap === setupB.cap && setupA.drag === setupB.drag &&
            setupA.grip === setupB.grip && setupA.downforce === setupB.downforce && setupA.gearing === setupB.gearing,
          replay: {
            schemaVersion: 1, name: track.name, trackId: fixture.trackId,
            seed: fixture.seed, dt: fixture.dtS, lengthM, track: fixture.track,
            runs: b ? { a, b } : { a },
          },
        });
      };
      worker.postMessage({
        type: training ? "train" : "simulate",
        fixture, caps: [setupA.cap ?? car.dynamicVehicle.maxSpeedMps, secondSetup.cap ?? car.dynamicVehicle.maxSpeedMps],
        setupIds: [setupA.drag, secondSetup.drag], grips: [setupA.grip, secondSetup.grip],
        downforceAreas: [setupA.downforce, secondSetup.downforce],
        fourWheel: true,
        gearSetupIds: [setupA.gearing, secondSetup.gearing],
        carId, ballastKg: [setupA.ballast, secondSetup.ballast], runCount: runMode === "single" ? 1 : 2,
        driverTuning: [tuningA, tuningB],
        driverCornerMemory: [memoryA, memoryB],
        lineStrategies: [lineA, lineB],
        training: training && {
          ...training, cornerMemory,
          lineOptions: {
            strategy: driverLine,
            memories: Object.fromEntries(Object.keys(LINE_STRATEGIES).map((candidate) => [
              candidate, driver.memories[lineMemoryKey(track.id, carId, candidate as LineStrategy)],
            ])),
          },
        },
      } satisfies SandboxWorkerRequest);
    } catch (reason) {
      finishTask();
      setError(reason instanceof Error ? reason.message : "Unable to run the simulation.");
    }
  }

  function simulate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (runMode !== "driver") startRun();
  }

  return (
    <main className="shell session-shell">
      <CircuitBrowser track={track} fixture={fixture} onChange={chooseTrack} disabled={progress !== null} />
      {car ? <VehicleProfile car={car} selection={<div className="garage" role="group" aria-label="Car">
        {Object.entries(fixture?.vehiclePresets ?? {}).map(([id, preset]) =>
          <button type="button" key={id} aria-pressed={id === carId} title={preset.name} disabled={progress !== null}
            onClick={() => { if (id !== carId) chooseCar(id); }}>
            <svg width="46" height="24" viewBox="-14 -8 28 16" aria-hidden="true">
              <VehicleMarker carId={id} color={id === carId ? "#ff4b37" : "#736b60"} />
            </svg>
            {carLabels[id] ?? preset.name}
          </button>)}
      </div>} /> : <div className="load-state vehicle-loading" role={loadError ? "alert" : "status"}>
        <p>{loadError || `Loading ${track.name}…`}</p>
        {loadError && <button type="button" onClick={() => { setLoadError(""); setLoadAttempt(loadAttempt + 1); }}>Try again</button>}
      </div>}
      {car && <form className={`sandbox-controls${runMode !== "compare" ? " single" : ""}`} onSubmit={simulate}>
        <div className="sandbox-options">
        <div className="view-modes" role="group" aria-label="Setup view">
          <button type="button" aria-pressed={!advanced} onClick={() => setAdvanced(false)}>Simple</button>
          <button type="button" aria-pressed={advanced} onClick={() => setAdvanced(true)}>Advanced</button>
        </div>
        <div className="view-modes run-modes" role="group" aria-label="Simulation mode">
          <button type="button" disabled={progress !== null} aria-pressed={runMode === "single"} onClick={() => chooseMode("single")}>Single lap</button>
          <button type="button" disabled={progress !== null} aria-pressed={runMode === "compare"} onClick={() => chooseMode("compare")}>Compare runs</button>
          <button type="button" disabled={progress !== null} aria-pressed={runMode === "driver"} onClick={() => chooseMode("driver")}>Driver lab</button>
        </div>
        </div>
        {runMode !== "driver" && <div className={`sandbox-driver-pickers${runMode === "single" ? " single" : ""}`}>
          <DriverPicker label={runMode === "single" ? "Driver" : "Run A driver"} value={driverIdA}
            profiles={roster.profiles} onChange={(id) => { setDriverIdA(id); setResult(null); setError(""); }} disabled={progress !== null} />
          {runMode === "compare" && <DriverPicker label="Run B driver" value={driverIdB}
            profiles={roster.profiles} onChange={(id) => { setDriverIdB(id); setResult(null); setError(""); }} disabled={progress !== null} />}
        </div>}
        {advanced ? <>
        <div className="setup-hints">
          <p id="drag-help"><strong>Drag</strong> Low drag is an experiment with less air resistance and lower throttle at steady speed.</p>
          <p id="grip-help"><strong>Tyre grip</strong> This sets grip at the reference tyre load. As a tyre takes more load, it gains less grip per extra kilogram.</p>
          <p id="downforce-help"><strong>Downforce</strong> Air presses the car into the track. The effect gets stronger at speed and gives the tyres more grip.</p>
          <p id="gearing-help"><strong>Gearing</strong> Short gears give the wheels more torque at the same engine RPM and reach shift points at lower speeds.</p>
        </div>
        <SetupControls run="A" title={runMode === "driver" ? "Driver lab car setup" : undefined} setup={setupA} car={car} onChange={(setup) => { setDraftA(setup); clearTraining(); }} disabled={progress !== null} />
        {runMode === "compare" && <SetupControls run="B" setup={setupB} car={car} onChange={setDraftB} disabled={progress !== null} />}
        </> : <>
          <SetupSummary run="A" title={runMode === "driver" ? "Driver lab car setup" : undefined} setup={setupA} car={car} />
          {runMode === "compare" && <SetupSummary run="B" setup={setupB} car={car} />}
        </>}
        {runMode !== "driver" && <div className="sandbox-actions">
          <button className="run-button" type="submit" disabled={progress !== null}>{runMode === "single" ? "Run lap" : "Run comparison"}</button>
          {progress !== null && <button type="button" className="cancel-run" onClick={finishTask}>Cancel</button>}
        </div>}
      </form>}
      {car && runMode === "driver" && <DriverLab key={driver.id}
        driver={driver}
        roster={roster.profiles}
        cornerMemory={cornerMemory}
        lineStrategy={driverLine}
        onLineChange={(lineStrategy) => editDriver((profile) => ({ ...profile, lineStrategy }))}
        onSelectDriver={selectDriver}
        onCreateDriver={createDriver}
        onRenameDriver={(name) => editDriver((profile) => ({ ...profile, name }))}
        onClearMemory={clearCornerMemory}
        onUseTrial={useTrial}
        settings={driverSettings}
        defaults={driverDefaults}
        onChange={updateDriver}
        onTrain={startRun}
        onTest={() => startRun()}
        onReset={() => updateDriver(null)}
        onCancel={finishTask}
        training={driverTask === "train"}
        testing={driverTask === "test"}
        progress={driverProgress}
        trials={trials}
        best={bestDriver}
      />}
      {progress !== null && driverTask !== "train" && <div className="simulation-progress" role="status">
        <span>{runMode === "single" ? "Simulating one lap in this browser" : "Simulating both laps in this browser"}</span>
        <progress aria-label="Simulation progress" max="1" value={progress} />
      </div>}
      {error && <p className="simulation-error" role="alert">{error}</p>}
      {result && car ? <>
        {result.ballastOnly && <p className="comparison-note">Same car and setup. Only ballast differs.</p>}
        {runMode === "driver" && <p className="comparison-note">Both drivers use the same car setup.</p>}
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
      <footer className="page-footer">OptiLine simulation{fixture && <span>Seed {fixture.seed} · {fixture.dtS} s timestep</span>}</footer>
    </main>
  );
}
