import "./driverLab.css";
import { useState } from "react";
import { DRIVER_LIMITS, type CornerMemory, type DriverTrainingMode, type DriverTrialSummary, type DriverTuning, type DriverTuningKey } from "./driverTraining";
import { DRIVER_NAME_LIMIT, type DriverProfile } from "./driverProfiles";
import { isLineStrategy, LINE_HELP, LINE_STRATEGIES, type LineStrategy } from "./lineStrategies";
import { formatLapTime } from "./speed";

type DriverCandidate = { settings: DriverTuning; cornerMemory: CornerMemory; lineStrategy: LineStrategy };

type DriverLabProps = {
  settings: DriverTuning;
  defaults: DriverTuning;
  driver: DriverProfile;
  roster: DriverProfile[];
  cornerMemory: CornerMemory;
  lineStrategy: LineStrategy;
  onLineChange: (line: LineStrategy) => void;
  onSelectDriver: (id: string) => void;
  onCreateDriver: (name: string) => void;
  onRenameDriver: (name: string) => void;
  onClearMemory: () => void;
  onUseTrial: (candidate: DriverCandidate) => void;
  onChange: (settings: DriverTuning) => void;
  onTrain: (options: { mode: DriverTrainingMode; settings: DriverTuning; adjustable: DriverTuningKey[]; budget: number }) => void;
  onTest: () => void;
  onReset: () => void;
  onCancel: () => void;
  training: boolean;
  testing: boolean;
  progress: { completed: number; total: number } | null;
  trials: DriverTrialSummary[];
  best: DriverCandidate | null;
};

const settingInfo: {
  key: DriverTuningKey;
  label: string;
  description: string;
}[] = [
  { key: "gripUse", label: "Tyre use", description: "Target share of cornering grip, limited by individual tyres. A higher target can carry more speed into corners." },
  { key: "brakingPreviewM", label: "Brake preview", description: "More preview adds an earlier safety margin. Braking distance adapts to speed and available grip." },
  { key: "steeringPreviewS", label: "Steering preview", description: "How far ahead it aims when steering toward the path." },
];

const trainingHelp: Record<DriverTrainingMode, string> = {
  explore: "Try each line, time each bend through its exit, then test a mix and refine corner speeds. Only a full simulated lap can win. Choose Use best driver to save it.",
  line: "Tests each line with the same car and driver controls, using any corner speeds saved for that line. Completed laps are ranked by time.",
  learn: "Learns where to back off after an incident, then tests faster speeds one corner at a time.",
  tune: "Searches the settings you’ve selected and ranks completed laps by time.",
};

function valueLabel(key: DriverTuningKey, value: number) {
  if (key === "gripUse") return `${Math.round(value * 100)}%`;
  return `${Number(value.toFixed(2))}${key === "brakingPreviewM" ? " m" : " s"}`;
}

function outcomeLabel(trial: DriverTrialSummary) {
  if (trial.completedLap && trial.lapTimeS !== null) return formatLapTime(trial.lapTimeS);
  if (trial.outcome === "off_track") return `Off track · ${(trial.progressM / 1000).toFixed(2)} km`;
  return "Lap incomplete";
}

export function DriverLab({
  driver, roster, cornerMemory, lineStrategy, onLineChange, onSelectDriver, onCreateDriver, onRenameDriver, onClearMemory, onUseTrial,
  settings, defaults, onChange, onTrain, onTest, onReset, onCancel,
  training, testing, progress, trials, best,
}: DriverLabProps) {
  const [adjustable, setAdjustable] = useState<DriverTuningKey[]>(["gripUse", "brakingPreviewM", "steeringPreviewS"]);
  const [budget, setBudget] = useState(16);
  const [mode, setMode] = useState<DriverTrainingMode>("explore");
  const [name, setName] = useState(driver.name);
  const busy = training || testing;
  const completedLaps = trials.filter((trial) => trial.completedLap).length;
  const trimmedName = name.trim();
  const duplicateName = roster.some((profile) => profile.id !== driver.id && profile.name.toLowerCase() === trimmedName.toLowerCase());
  const canSaveName = Boolean(trimmedName) && trimmedName !== driver.name && !duplicateName;

  function toggleAdjustable(key: DriverTuningKey) {
    setAdjustable((current) => current.includes(key)
      ? current.filter((item) => item !== key)
      : [...current, key]);
  }

  function trialRow(trial: DriverTrialSummary, attempt: number) {
    return (
      <li key={attempt}>
        <span>{attempt}. {outcomeLabel(trial)}{trial.incident?.cornerName ? ` · ${trial.incident.cornerName}` : ""}</span>
        <small>{LINE_STRATEGIES[trial.lineStrategy]}{trial.lineStrategy !== trial.effectiveLineStrategy && ` · ${LINE_STRATEGIES[trial.effectiveLineStrategy].toLowerCase()} fallback`} · {valueLabel("gripUse", trial.settings.gripUse)} grip · {valueLabel("brakingPreviewM", trial.settings.brakingPreviewM)} brake · {valueLabel("steeringPreviewS", trial.settings.steeringPreviewS)} steer</small>
        {trial.lineStrategy === "adaptive" && trial.cornerMemory.some(m => m.lineStyle) &&
          <details className="driver-memory">
            <summary>Corner choices for this lap</summary>
            <ul>{trial.cornerMemory.filter(m => m.lineStyle).sort((a, b) => a.centerM - b.centerM).map(m =>
              <li key={m.cornerId}>{m.cornerName} · {LINE_STRATEGIES[m.lineStyle!]} · {Math.round(m.speedScale * 100)}% pace</li>)}</ul>
          </details>}
        {trial.learningEvent && <small className="driver-learning-event">Pace adjustment · {trial.learningEvent.cornerName} · {Math.round(trial.learningEvent.speedScale * 100)}% pace setting</small>}
        <div className="driver-actions">
          <button type="button" className="driver-value-reset" onClick={() => onUseTrial(trial)} disabled={busy} aria-label={`Use settings from attempt ${attempt}`}>Try this driver</button>
          {trial.outcome === "off_track" && trial.learningEvent && <button type="button" className="driver-value-reset"
            onClick={() => onUseTrial({ settings: trial.settings, cornerMemory: trial.learnedCornerMemory, lineStrategy: trial.lineStrategy })}
            disabled={busy} aria-label={`Use correction from attempt ${attempt}`}>Use correction</button>}
        </div>
      </li>
    );
  }

  return (
    <section className="driver-lab" aria-labelledby="driver-lab-title">
      <header className="driver-lab-heading">
        <div>
          <h2 id="driver-lab-title">Driver <em>Lab.</em></h2>
        </div>
        <button className="driver-reset" type="button" onClick={onReset} disabled={busy}>Reset grip and previews</button>
      </header>
      <div className="driver-roster">
        <label>Saved driver
          <select value={driver.id} onChange={(event) => onSelectDriver(event.target.value)} disabled={busy}>
            {roster.map((profile) => <option key={profile.id} value={profile.id}>{profile.name}</option>)}
          </select>
        </label>
        <label>Driver name
          <input maxLength={DRIVER_NAME_LIMIT} value={name} onChange={(event) => setName(event.target.value)} disabled={busy} />
        </label>
        <div className="driver-actions">
          <button type="button" onClick={() => onRenameDriver(trimmedName)} disabled={busy || !canSaveName}>Rename driver</button>
          <button type="button" onClick={() => onCreateDriver(trimmedName)} disabled={busy || !canSaveName || trimmedName.toLowerCase() === driver.name.toLowerCase()}>Create driver</button>
        </div>
        {duplicateName && <p role="status">Choose a different driver name.</p>}
      </div>
      <p className="driver-lab-intro">Driver settings travel across cars and tracks. Corner lines and speeds are saved separately for each car, track, and line.</p>
      <div className="driver-line-choice">
        <label>Racing line
          <select value={lineStrategy} onChange={(event) => {
            if (isLineStrategy(event.target.value)) onLineChange(event.target.value);
          }} disabled={busy}>
            {Object.entries(LINE_STRATEGIES).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </label>
        <p>{LINE_HELP[lineStrategy]}</p>
      </div>
      <div className="driver-tunings">
        {settingInfo.map(({ key, label, description }) => (
          <div className="driver-tuning" key={key}>
            <label htmlFor={`driver-${key}`}>
              <span className="driver-tuning-heading">{label}<strong>{valueLabel(key, settings[key])}</strong></span>
              <input id={`driver-${key}`} type="range" min={DRIVER_LIMITS[key].min} max={DRIVER_LIMITS[key].max} step={DRIVER_LIMITS[key].step} value={settings[key]}
                aria-label={label} aria-valuetext={valueLabel(key, settings[key])}
                disabled={busy}
                onChange={(event) => onChange({ ...settings, [key]: Number(event.target.value) })} />
            </label>
            <p>{description}</p>
            {mode === "tune" && <label className="driver-train-switch">
              <input type="checkbox" checked={adjustable.includes(key)} onChange={() => toggleAdjustable(key)} disabled={busy} aria-label={`Tune ${label.toLowerCase()} during training`} />
              Tune this during training
            </label>}
            {settings[key] !== defaults[key] && <button type="button" className="driver-value-reset" disabled={busy}
              onClick={() => onChange({ ...settings, [key]: defaults[key] })}>Use reference {valueLabel(key, defaults[key])}</button>}
          </div>
        ))}
      </div>
      {cornerMemory.length > 0 && <details className="driver-memory">
        <summary>{cornerMemory.length} learned {cornerMemory.length === 1 ? "corner" : "corners"} for this car, track, and line</summary>
        <ul>{[...cornerMemory].sort((a, b) => a.centerM - b.centerM).map((margin) =>
          <li key={margin.cornerId}>{margin.cornerName}{margin.lineStyle && ` · ${LINE_STRATEGIES[margin.lineStyle]}`} · {Math.round(margin.speedScale * 100)}% pace setting</li>,
        )}</ul>
        <button className="driver-value-reset" type="button" onClick={onClearMemory} disabled={busy}>Clear learned corners</button>
      </details>}
      <div className="driver-train-controls">
        <label>Training mode
          <select value={mode} onChange={(event) => setMode(event.target.value as DriverTrainingMode)} disabled={busy}>
            <option value="explore">Explore lines &amp; pace</option>
            <option value="line">Search racing lines</option>
            <option value="learn">Learn corners</option>
            <option value="tune">Tune driver settings</option>
          </select>
        </label>
        {mode !== "line" && <label>Training laps
          <select value={budget} onChange={(event) => setBudget(Number(event.target.value))} disabled={busy}>
            {[8, 16, 24].map((count) => <option key={count} value={count}>Up to {count} attempts</option>)}
          </select>
        </label>}
        <div className="driver-actions">
          <button className="driver-test" type="button" onClick={onTest} disabled={busy}>Test driver</button>
          {training
            ? <button className="driver-train cancel" type="button" onClick={onCancel}>Stop training</button>
            : <button className="driver-train" type="button" onClick={() => onTrain({ mode, settings, adjustable, budget: mode === "line" ? Object.keys(LINE_STRATEGIES).length : budget })}
              disabled={busy || (mode === "tune" && adjustable.length === 0)}>{mode === "line" ? "Compare lines" : "Train driver"}</button>}
          {testing && <button className="driver-train cancel" type="button" onClick={onCancel}>Stop test</button>}
        </div>
      </div>
      <p className="driver-mode-help">{trainingHelp[mode]}</p>
      {training && progress && <div className="driver-progress" role="status">
        <span>{`Training attempt ${Math.min(progress.completed + 1, progress.total)} of ${progress.total}`}</span>
        <progress aria-label="Driver training progress" max={progress.total} value={progress.completed} />
      </div>}
      {trials.length > 0 && <div className="driver-trials">
        <div className="driver-trials-header"><h3>Training results</h3><span>{completedLaps} of {trials.length} laps completed</span></div>
        <ol>
          {trials.slice(-5).reverse().map((trial, index) => trialRow(trial, trials.length - index))}
        </ol>
        {trials.length > 5 && <details className="driver-all-trials">
          <summary>Earlier attempts</summary>
          <ol>
            {trials.slice(0, -5).map((trial, index) => trialRow(trial, index + 1))}
          </ol>
        </details>}
      </div>}
      {best && <div className="driver-best">
        <p><strong>{completedLaps ? "Best tested driver" : "Furthest attempt"}</strong> {LINE_STRATEGIES[best.lineStrategy]} · {valueLabel("gripUse", best.settings.gripUse)} tyre use · {best.settings.brakingPreviewM} m brake · {best.settings.steeringPreviewS.toFixed(2)} s steer{best.cornerMemory.length > 0 ? ` · ${best.cornerMemory.length} learned corners` : ""}</p>
        <button type="button" onClick={() => onUseTrial(best)} disabled={busy}>{completedLaps ? "Use best driver" : "Try furthest attempt"}</button>
      </div>}
    </section>
  );
}
