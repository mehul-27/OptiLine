import "./driverLab.css";
import { useState } from "react";
import { DRIVER_LIMITS, type DriverTrialSummary, type DriverTuning, type DriverTuningKey } from "./driverTraining";

type DriverLabProps = {
  settings: DriverTuning;
  defaults: DriverTuning;
  onChange: (settings: DriverTuning) => void;
  onTrain: (options: { settings: DriverTuning; adjustable: DriverTuningKey[]; budget: number }) => void;
  onTest: () => void;
  onReset: () => void;
  onCancel: () => void;
  training: boolean;
  testing: boolean;
  progress: { completed: number; total: number } | null;
  trials: DriverTrialSummary[];
  best: DriverTuning | null;
};

const settingInfo: {
  key: DriverTuningKey;
  label: string;
  description: string;
}[] = [
  { key: "gripUse", label: "Tyre use", description: "Share of tyre grip the driver plans to use. A higher target can carry more speed into corners." },
  { key: "brakingPreviewM", label: "Brake preview", description: "How far ahead it checks for a corner before braking." },
  { key: "steeringPreviewS", label: "Steering preview", description: "How far ahead it aims when steering toward the path." },
];

function valueLabel(key: DriverTuningKey, value: number) {
  if (key === "gripUse") return `${Math.round(value * 100)}%`;
  return `${Number(value.toFixed(2))}${key === "brakingPreviewM" ? " m" : " s"}`;
}

function outcomeLabel(trial: DriverTrialSummary) {
  if (trial.completedLap && trial.lapTimeS !== null) return `${trial.lapTimeS.toFixed(3)} s`;
  if (trial.outcome === "off_track") return `Off track · ${(trial.progressM / 1000).toFixed(2)} km`;
  return "Lap incomplete";
}

export function DriverLab({
  settings, defaults, onChange, onTrain, onTest, onReset, onCancel,
  training, testing, progress, trials, best,
}: DriverLabProps) {
  const [adjustable, setAdjustable] = useState<DriverTuningKey[]>(["gripUse", "brakingPreviewM", "steeringPreviewS"]);
  const [budget, setBudget] = useState(16);
  const busy = training || testing;
  const completedLaps = trials.filter((trial) => trial.completedLap).length;

  function toggleAdjustable(key: DriverTuningKey) {
    setAdjustable((current) => current.includes(key)
      ? current.filter((item) => item !== key)
      : [...current, key]);
  }

  function trialRow(trial: DriverTrialSummary, attempt: number) {
    return (
      <li key={attempt}>
        <span>{attempt}. {outcomeLabel(trial)}</span>
        <small>{valueLabel("gripUse", trial.settings.gripUse)} grip · {valueLabel("brakingPreviewM", trial.settings.brakingPreviewM)} brake · {valueLabel("steeringPreviewS", trial.settings.steeringPreviewS)} steer</small>
        <button type="button" className="driver-value-reset" onClick={() => onChange(trial.settings)} disabled={busy} aria-label={`Use settings from attempt ${attempt}`}>Try these settings</button>
      </li>
    );
  }

  return (
    <section className="driver-lab" aria-labelledby="driver-lab-title">
      <header className="driver-lab-heading">
        <div>
          <h2 id="driver-lab-title">Driver <em>Lab.</em></h2>
        </div>
        <button className="driver-reset" type="button" onClick={onReset} disabled={busy}>Reset driver</button>
      </header>
      <p className="driver-lab-intro">Adjust the driver, then run it or train it on this track. Training compares simulated laps and keeps the quickest completed lap.</p>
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
            <label className="driver-train-switch">
              <input type="checkbox" checked={adjustable.includes(key)} onChange={() => toggleAdjustable(key)} disabled={busy} aria-label={`Tune ${label.toLowerCase()} during training`} />
              Tune this during training
            </label>
            {settings[key] !== defaults[key] && <button type="button" className="driver-value-reset" disabled={busy}
              onClick={() => onChange({ ...settings, [key]: defaults[key] })}>Use reference {valueLabel(key, defaults[key])}</button>}
          </div>
        ))}
      </div>
      <div className="driver-train-controls">
        <label>Training laps
          <select value={budget} onChange={(event) => setBudget(Number(event.target.value))} disabled={busy}>
            {[8, 16, 24].map((count) => <option key={count} value={count}>Up to {count} attempts</option>)}
          </select>
        </label>
        <div className="driver-actions">
          <button className="driver-test" type="button" onClick={onTest} disabled={busy}>Test driver</button>
          {training
            ? <button className="driver-train cancel" type="button" onClick={onCancel}>Stop training</button>
            : <button className="driver-train" type="button" onClick={() => onTrain({ settings, adjustable, budget })}
              disabled={busy || adjustable.length === 0}>Train driver</button>}
          {testing && <button className="driver-train cancel" type="button" onClick={onCancel}>Stop test</button>}
        </div>
      </div>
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
        <p><strong>{completedLaps ? "Best trained driver" : "Furthest attempt"}</strong> {valueLabel("gripUse", best.gripUse)} tyre use · {best.brakingPreviewM} m brake · {best.steeringPreviewS.toFixed(2)} s steer</p>
        <button type="button" onClick={() => onChange(best)} disabled={busy}>Use best settings</button>
      </div>}
    </section>
  );
}
