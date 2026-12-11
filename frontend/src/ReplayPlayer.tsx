import { useMemo, useState } from "react";
import { usePlayback } from "./usePlayback";
import { formatSpeed } from "./speed";
import { deltaAtSharedDistance, firstPassages } from "./lapDelta";
import { wheelGripCapacityN, type GripConfig } from "./sandboxDynamics";

type Point = [number, number];
export type Frame = [
  time: number, x: number, y: number, heading: number, speed: number,
  throttle: number, brake: number, progress: number, tyreUtilization?: number,
  frontLoadN?: number, rearLoadN?: number, downforceN?: number,
  frontLeftLoadN?: number, frontRightLoadN?: number, rearLeftLoadN?: number, rearRightLoadN?: number,
  frontLeftGrip?: number, frontRightGrip?: number, rearLeftGrip?: number, rearRightGrip?: number,
  gear?: number, engineRpm?: number,
];
export type Run = {
  label: string;
  outcome: string;
  lapTime: number | null;
  speedCapMps: number;
  manualSpeedLimit?: boolean;
  tyreModel?: { config: GripConfig; referenceGrip: number };
  setupLabel?: string;
  frames: Frame[];
};
export type Replay = {
  schemaVersion: number;
  name: string;
  trackId: string;
  seed: number;
  dt: number;
  lengthM: number;
  track: { outer: Point[]; inner: Point[]; gate: { line: [Point, Point]; forward: Point } };
  runs: Record<string, Run>;
};

const mapWidth = 760;
const mapHeight = 390;

function clock(time: number): string {
  const tenths = Math.floor(time * 10 + 1e-7);
  const minutes = Math.floor(tenths / 600);
  const seconds = Math.floor(tenths / 10) % 60;
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}.${tenths % 10}`;
}

function getFrame(frames: Frame[], dt: number, time: number): Frame {
  const afterIndex = Math.min(frames.length - 1, Math.ceil(time / dt - 1e-8));
  const after = frames[afterIndex];
  if (afterIndex === 0 || time >= after[0]) return after;
  const before = frames[afterIndex - 1];
  const mix = (time - before[0]) / (after[0] - before[0]);
  const lerp = (a: number, b: number) => a + (b - a) * mix;
  const headingDelta = Math.atan2(Math.sin(after[3] - before[3]), Math.cos(after[3] - before[3]));
  return [
    time, lerp(before[1], after[1]), lerp(before[2], after[2]), before[3] + headingDelta * mix,
    lerp(before[4], after[4]), after[5], after[6], lerp(before[7], after[7]),
    after[8], after[9], after[10], after[11], after[12], after[13], after[14], after[15],
    after[16], after[17], after[18], after[19],
    after[20], after[21],
  ];
}

function Circuit({ replay, run, frame, otherRun, otherFrame, focus, lapDelta }: {
  replay: Replay;
  run: Run;
  frame: Frame;
  otherRun?: Run;
  otherFrame?: Frame;
  focus: string;
  lapDelta: number | null;
}) {
  const mesh = useMemo(() => {
    const { outer, inner, gate } = replay.track;
    const xs = outer.map(([x]) => x);
    const ys = outer.map(([, y]) => y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const scale = Math.min((mapWidth - 88) / (maxX - minX), (mapHeight - 66) / (maxY - minY));
    const project = (x: number, y: number): Point => [
      mapWidth / 2 + (x - (minX + maxX) / 2) * scale,
      mapHeight / 2 - (y - (minY + maxY) / 2) * scale,
    ];
    const path = (points: Point[]) => points.map(([x, y], index) => {
      const [sx, sy] = project(x, y);
      return `${index === 0 ? "M" : "L"}${sx.toFixed(2)} ${sy.toFixed(2)}`;
    }).join(" ");
    return {
      project,
      course: `${path(outer)}Z ${path(inner)}Z`,
      trail: path(run.frames.map(([, x, y]) => [x, y])),
      otherTrail: otherRun && path(otherRun.frames.map(([, x, y]) => [x, y])),
      gate: gate.line.map(([x, y]) => project(x, y)),
    };
  }, [replay, run, otherRun]);
  const [a, b] = mesh.gate;
  const trail = (sample: Frame, vehicleRun: Run, path: string, alternate = false) => {
    const ratio = Math.max(0, Math.min(1, sample[7] / Math.max(1, vehicleRun.frames.at(-1)![7])));
    return ratio > 0 && (
      <path d={path} className={alternate ? "driven-line alternate" : "driven-line"}
        pathLength="1" strokeDasharray={`${ratio} 1`} />
    );
  };
  const car = (sample: Frame, alternate = false) => {
    const [x, y] = mesh.project(sample[1], sample[2]);
    return (
      <g transform={`translate(${x} ${y}) rotate(${-sample[3] * 180 / Math.PI})`}>
        <path className={alternate ? "car alternate" : "car"} d="M 10 0 L -7 -5 L -4 0 L -7 5 Z" />
      </g>
    );
  };
  return (
    <div className="map">
      <svg viewBox={`0 0 ${mapWidth} ${mapHeight}`} role="img" aria-label={`${replay.name} circuit and vehicle position`}>
        <path d={mesh.course} className="course" fillRule="evenodd" />
        <path d={mesh.trail} className="recorded-line" />
        {trail(frame, run, mesh.trail)}
        {otherRun && otherFrame && mesh.otherTrail && trail(otherFrame, otherRun, mesh.otherTrail, true)}
        <circle cx={(a[0] + b[0]) / 2} cy={(a[1] + b[1]) / 2} r="4.5" className="gate" />
        <g className="vehicle-markers">
          {focus === "b" ? <>{car(frame)}{otherFrame && car(otherFrame, true)}</>
            : <>{otherFrame && car(otherFrame, true)}{car(frame)}</>}
        </g>
      </svg>
      {lapDelta !== null && <div className={`map-delta${lapDelta < -0.0005 ? " ahead" : lapDelta > 0.0005 ? " behind" : ""}`} role="group" aria-label="Lap delta, run B versus run A">
        <span>Lap delta · B vs A</span>
        <strong>{Math.abs(lapDelta) < 0.0005 ? "0.000" : `${lapDelta > 0 ? "+" : "−"}${Math.abs(lapDelta).toFixed(3)}`}&nbsp;s</strong>
      </div>}
      <div className="map-legend">
        <span className="car-key" /> {otherRun ? run.label : "Vehicle"}
        {otherRun && <><span className="car-key alternate" /> {otherRun.label}</>}
        <span className="gate-key" /> Start/finish
      </div>
    </div>
  );
}

function SpeedTrace({ run, time, duration }: { run: Run; time: number; duration: number }) {
  const showCap = run.manualSpeedLimit !== false;
  const peakSpeed = useMemo(() => Math.max(...run.frames.map((frame) => frame[4])), [run]);
  const scaleMax = showCap ? run.speedCapMps : Math.max(1, peakSpeed);
  const trace = useMemo(() => run.frames.map(([t, , , , speed]) => (
    `${(6 + 336 * t / duration).toFixed(2)},${(64 - 52 * speed / scaleMax).toFixed(2)}`
  )).join(" "), [run, duration, scaleMax]);
  const shifts = useMemo(() => run.frames.flatMap((frame, index) => {
    const previous = run.frames[index - 1];
    if (!previous || frame[20] === undefined || frame[20] === previous[20]) return [];
    return [{ time: previous[0], speed: previous[4], gear: frame[20] }];
  }), [run]);
  const cursor = 6 + 336 * time / duration;
  return (
    <div className="speed-trace">
      <div className="telemetry-title">{shifts.length ? "Speed & shifts" : "Speed trace"} <span>{showCap ? `Limit ${formatSpeed(run.speedCapMps)}` : `Peak ${formatSpeed(peakSpeed)}`}</span></div>
      <svg viewBox="0 0 348 70" role="img" aria-label={shifts.length ? "Vehicle speed with gear changes and replay cursor" : "Vehicle speed across the lap with replay cursor"}>
        {showCap && <line x1="6" x2="342" y1="12" y2="12" className="speed-cap-line" />}
        <line x1="6" x2="342" y1="64" y2="64" className="trace-grid" />
        <polyline points={trace} className="trace-speed" vectorEffect="non-scaling-stroke" />
        {shifts.map((shift) => {
          const x = 6 + 336 * shift.time / duration;
          return <line key={shift.time} x1={x} x2={x} y1="55" y2="64" className="shift-tick">
            <title>{`Gear ${shift.gear} at ${clock(shift.time)} · ${formatSpeed(shift.speed)}`}</title>
          </line>;
        })}
        <line x1={cursor} x2={cursor} y1="6" y2="67" className="trace-cursor" />
      </svg>
    </div>
  );
}

function CommandTrace({ frames, time, duration }: { frames: Frame[]; time: number; duration: number }) {
  const hasGrip = frames.at(-1)?.[8] !== undefined;
  const paths = useMemo(() => (hasGrip ? [5, 6, 8] : [5, 6]).map((channel) => {
    const x = (t: number) => (t / duration) * 336 + 6;
    const y = (value: number) => 105 - value * 94;
    let path = `M 6 ${y(frames[1]?.[channel] ?? 0)}`;
    for (let i = 1; i < frames.length; i += 1) {
      path += ` H ${x(frames[i][0]).toFixed(2)}`;
      if (i + 1 < frames.length && frames[i + 1][channel] !== frames[i][channel]) {
        path += ` V ${y(frames[i + 1][channel] ?? 0).toFixed(2)}`;
      }
    }
    return path;
  }), [frames, duration, hasGrip]);
  return (
    <>
      <div className="telemetry-title">{hasGrip ? "Pedal commands & tyre grip" : "Pedal commands"} <span>0–100%</span></div>
      <div className="trace">
        <svg viewBox="0 0 348 112" role="img" aria-label={hasGrip ? "Accelerator, brake, and peak grip use with replay cursor" : "Recorded accelerator and brake commands with replay cursor"}>
          {[11, 58, 105].map((y) => <line key={y} x1="6" x2="342" y1={y} y2={y} className="trace-grid" />)}
          <path d={paths[0]} className="trace-throttle" vectorEffect="non-scaling-stroke" />
          <path d={paths[1]} className="trace-brake" vectorEffect="non-scaling-stroke" />
          {hasGrip && <path d={paths[2]} className="trace-grip" vectorEffect="non-scaling-stroke" />}
          <line x1={6 + 336 * time / duration} x2={6 + 336 * time / duration} y1="8" y2="107" className="trace-cursor" />
        </svg>
        <div className="trace-axis"><span>0:00</span><span>{clock(duration / 2)}</span><span>{clock(duration)}</span></div>
      </div>
    </>
  );
}

function SignalMeter({ label, value, kind }: { label: string; value: number; kind: "throttle" | "brake" | "grip" }) {
  const percentage = Math.round(value * 100);
  return (
    <div className={`pedal ${kind}`}>
      <div className="pedal-label"><span>{label}</span><strong>{percentage}%</strong></div>
      <meter min="0" max="100" value={percentage} aria-label={label} />
    </div>
  );
}

function AxleLoads({ front, rear, downforce }: { front: number; rear: number; downforce: number }) {
  const frontShare = front / (front + rear) * 100;
  return (
    <div className="axle-loads">
      <div className="telemetry-title">Axle loads <span>Vertical force</span></div>
      <dl>
        <div><dt>Front</dt><dd>{(front / 1000).toFixed(2)}&nbsp;kN</dd></div>
        <div><dt>Rear</dt><dd>{(rear / 1000).toFixed(2)}&nbsp;kN</dd></div>
        <div><dt>Downforce</dt><dd>{(downforce / 1000).toFixed(2)}&nbsp;kN</dd></div>
      </dl>
      <div className="axle-balance" aria-hidden="true"><span style={{ width: `${frontShare}%` }} /></div>
    </div>
  );
}

function WheelLoads({ loads, grips, tyreModel }: { loads: number[]; grips: Array<number | undefined>; tyreModel?: Run["tyreModel"] }) {
  return (
    <div className="wheel-loads">
      <div className="telemetry-title">Tyre telemetry <span>Load / Grip used</span></div>
      <dl>
        {["Front left", "Front right", "Rear left", "Rear right"].map((label, index) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{(loads[index] / 1000).toFixed(2)}&nbsp;kN {grips[index] !== undefined && <small>{Math.round(grips[index] * 100)}%</small>}</dd>
            {tyreModel && <dd className="tyre-force-limit">
              {(wheelGripCapacityN(loads[index], tyreModel.config, tyreModel.referenceGrip) / 1000).toFixed(2)}&nbsp;kN force limit
            </dd>}
          </div>
        ))}
      </dl>
    </div>
  );
}

function TransportIcon({ kind }: { kind: "rewind" | "stop" | "play" | "pause" }) {
  const icons = {
    rewind: "M 3 5 H 5 V 19 H 3 Z M 7 12 L 20 4 V 20 Z",
    stop: "M 6 6 H 18 V 18 H 6 Z",
    play: "M 7 4 L 21 12 L 7 20 Z",
    pause: "M 6 5 H 10 V 19 H 6 Z M 14 5 H 18 V 19 H 14 Z",
  };
  return <svg viewBox="0 0 24 24" aria-hidden="true"><path d={icons[kind]} fill="currentColor" /></svg>;
}

export function ReplayPlayer({ replay, run, comparison, compact = false }: {
  replay: Replay; run: Run; comparison?: Run; compact?: boolean;
}) {
  const [rate, setRate] = useState(10);
  const [focus, setFocus] = useState("a");
  const duration = Math.max(run.frames.at(-1)![0], comparison?.frames.at(-1)?.[0] ?? 0);
  const { time, playing, playPause, stop, rewind, seek } = usePlayback(duration, rate);
  const primaryFrame = getFrame(run.frames, replay.dt, time);
  const comparisonFrame = comparison && getFrame(comparison.frames, replay.dt, time);
  const passages = useMemo(() => comparison && [firstPassages(run.frames), firstPassages(comparison.frames)], [run, comparison]);
  let lapDelta: number | null = null;
  if (comparison && comparisonFrame && passages) {
    lapDelta = time >= duration && run.lapTime !== null && comparison.lapTime !== null
      ? comparison.lapTime - run.lapTime
      : deltaAtSharedDistance(passages[0], passages[1], primaryFrame[7], comparisonFrame[7]);
  }
  const activeRun = focus === "b" && comparison ? comparison : run;
  const frame = focus === "b" && comparisonFrame ? comparisonFrame : primaryFrame;
  const finished = time >= activeRun.frames.at(-1)![0];
  const outcome = activeRun.outcome === "lap_complete" ? "Lap complete" : activeRun.outcome === "off_track" ? "Off track" : "Time limit";
  const distance = Math.max(0, frame[7]) / 1000;
  const atCap = !finished && activeRun.manualSpeedLimit !== false && frame[4] >= activeRun.speedCapMps - 0.005;
  const coastingAtCap = atCap && frame[5] === 0 && frame[6] === 0;
  const holdingCap = atCap && activeRun.setupLabel && frame[5] > 0;
  const playingLabel = playing ? "Pause" : "Play";
  return (
    <section className="workbench" aria-label="Replay player">
      <div className="replay-grid">
        <section className="circuit-panel">
          <div className="panel-heading">
            <h2>{replay.name}</h2>
            <span className="panel-meta">{(replay.lengthM / 1000).toFixed(3)} km</span>
          </div>
          <Circuit replay={replay} run={run} frame={primaryFrame} otherRun={comparison} otherFrame={comparisonFrame} focus={focus} lapDelta={lapDelta} />
        </section>
        <section className="telemetry-panel" aria-label="Vehicle telemetry">
          <div className="panel-heading"><h2>Vehicle <em>Telemetry</em></h2></div>
          <div className="telemetry-body">
            {comparison && (
              <label className="telemetry-run">
                Show telemetry for
                <select value={focus} onChange={(event) => setFocus(event.target.value)}>
                  <option value="a">{run.label}{run.setupLabel && ` · ${run.setupLabel}`}</option>
                  <option value="b">{comparison.label}{comparison.setupLabel && ` · ${comparison.setupLabel}`}</option>
                </select>
              </label>
            )}
            <div className="stats">
              <div><span>Speed</span><strong>{Math.round(frame[4] * 3.6)} <small>km/h</small></strong></div>
              <div><span>Distance</span><strong>{distance.toFixed(2)} <small>km</small></strong></div>
              {!compact && frame[20] !== undefined && frame[21] !== undefined && <>
                <div><span>Gear</span><strong>{frame[20]}</strong></div>
                <div><span>Engine speed</span><strong>{Math.round(frame[21]).toLocaleString("en-US")} <small>RPM</small></strong></div>
              </>}
            </div>
            <div className="pedals">
              <SignalMeter label="Accelerator" value={frame[5]} kind="throttle" />
              <SignalMeter label="Brake" value={frame[6]} kind="brake" />
              {frame[8] !== undefined && <SignalMeter label={frame[12] === undefined ? "Peak axle grip used" : "Peak tyre grip used"} value={frame[8]} kind="grip" />}
            </div>
            {coastingAtCap && <p className="pedal-note">At the speed cap · zero pedal input</p>}
            {holdingCap && <p className="pedal-note">Holding the speed cap with throttle</p>}
            {!compact && frame[9] !== undefined && frame[10] !== undefined && frame[11] !== undefined && (
              <AxleLoads front={frame[9]} rear={frame[10]} downforce={frame[11]} />
            )}
            {!compact && frame[12] !== undefined && frame[13] !== undefined && frame[14] !== undefined && frame[15] !== undefined && (
              <WheelLoads loads={[frame[12], frame[13], frame[14], frame[15]]} grips={[frame[16], frame[17], frame[18], frame[19]]} tyreModel={activeRun.tyreModel} />
            )}
            {!compact && <>
              <SpeedTrace run={activeRun} time={time} duration={duration} />
              <CommandTrace frames={activeRun.frames} time={time} duration={duration} />
            </>}
            <div className="replay-status" role="status">
              <span>{finished ? outcome : playing ? "Playing" : time === 0 ? "Ready" : "Paused"}</span>
              {finished && activeRun.lapTime !== null && <strong>{activeRun.lapTime.toFixed(3)} s</strong>}
            </div>
          </div>
        </section>
      </div>
      <div className="transport">
        <div className="transport-buttons">
          <button type="button" onClick={rewind}><TransportIcon kind="rewind" /> <span>Rewind</span></button>
          <button type="button" onClick={stop}><TransportIcon kind="stop" /> <span>Stop</span></button>
          <button type="button" className="play-button" onClick={playPause}>
            <TransportIcon kind={playing ? "pause" : "play"} /> <span>{playingLabel}</span>
          </button>
        </div>
        <div className="timeline">
          <div className="time-labels"><label htmlFor="timeline">Timeline</label><span>{clock(time)} <i>/</i> {clock(duration)}</span></div>
          <input id="timeline" type="range" min="0" max={duration} step="0.1" value={time}
            aria-valuetext={`${clock(time)} of ${clock(duration)}`}
            onChange={(event) => seek(event.currentTarget.valueAsNumber)} />
        </div>
        <label className="rate">Playback
          <select value={rate} onChange={(event) => setRate(Number(event.target.value))}>
            {[1, 2, 5, 10, 20].map((speed) => <option key={speed} value={speed}>{speed}×</option>)}
          </select>
        </label>
      </div>
    </section>
  );
}
