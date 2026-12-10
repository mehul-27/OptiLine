import { useEffect, useMemo, useState } from "react";
import { usePlayback } from "./usePlayback";

type Point = [number, number];
type Frame = [time: number, x: number, y: number, heading: number, speed: number, throttle: number, brake: number, progress: number];
type Run = {
  label: string;
  outcome: string;
  lapTime: number | null;
  speedCapMps: number;
  frames: Frame[];
};
type Replay = {
  schemaVersion: number;
  name: string;
  trackId: string;
  seed: number;
  dt: number;
  lengthM: number;
  track: { outer: Point[]; inner: Point[]; gate: { line: [Point, Point]; forward: Point } };
  runs: Record<string, Run>;
};
type CatalogEntry = { id: string; name: string; file: string };

const replayRoot = `${import.meta.env.BASE_URL}replays/`;
const mapWidth = 760;
const mapHeight = 390;

async function loadJson<T>(file: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(replayRoot + file, { signal });
  if (!response.ok) throw new Error(`Replay request failed (HTTP ${response.status})`);
  return response.json() as Promise<T>;
}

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
  ];
}

function Circuit({ replay, run, frame }: { replay: Replay; run: Run; frame: Frame }) {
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
      gate: gate.line.map(([x, y]) => project(x, y)),
    };
  }, [replay, run]);
  const [x, y] = mesh.project(frame[1], frame[2]);
  const [a, b] = mesh.gate;
  const ratio = Math.max(0, Math.min(1, frame[7] / Math.max(1, run.frames.at(-1)![7])));
  return (
    <div className="map">
      <svg viewBox={`0 0 ${mapWidth} ${mapHeight}`} role="img" aria-label={`${replay.name} circuit and vehicle position`}>
        <path d={mesh.course} className="course" fillRule="evenodd" />
        <path d={mesh.trail} className="recorded-line" />
        {ratio > 0 && <path d={mesh.trail} className="driven-line" pathLength="1" strokeDasharray={`${ratio} 1`} />}
        <circle cx={(a[0] + b[0]) / 2} cy={(a[1] + b[1]) / 2} r="4.5" className="gate" />
        <g transform={`translate(${x} ${y}) rotate(${-frame[3] * 180 / Math.PI})`}>
          <path className="car" d="M 10 0 L -7 -5 L -4 0 L -7 5 Z" />
        </g>
      </svg>
      <div className="map-legend"><span className="car-key" /> Vehicle <span className="gate-key" /> Start/finish</div>
    </div>
  );
}

function PedalTrace({ frames, time, duration }: { frames: Frame[]; time: number; duration: number }) {
  const paths = useMemo(() => [5, 6].map((channel) => {
    const x = (t: number) => (t / duration) * 336 + 6;
    const y = (value: number) => 105 - value * 94;
    let path = `M 6 ${y(frames[1]?.[channel] ?? 0)}`;
    for (let i = 1; i < frames.length; i += 1) {
      path += ` H ${x(frames[i][0]).toFixed(2)}`;
      if (i + 1 < frames.length && frames[i + 1][channel] !== frames[i][channel]) {
        path += ` V ${y(frames[i + 1][channel]).toFixed(2)}`;
      }
    }
    return path;
  }), [frames, duration]);
  return (
    <div className="trace">
      <svg viewBox="0 0 348 112" role="img" aria-label="Recorded accelerator and brake commands with replay cursor">
        {[11, 58, 105].map((y) => <line key={y} x1="6" x2="342" y1={y} y2={y} className="trace-grid" />)}
        <path d={paths[0]} className="trace-throttle" vectorEffect="non-scaling-stroke" />
        <path d={paths[1]} className="trace-brake" vectorEffect="non-scaling-stroke" />
        <line x1={6 + 336 * time / duration} x2={6 + 336 * time / duration} y1="8" y2="107" className="trace-cursor" />
      </svg>
      <div className="trace-axis"><span>0:00</span><span>{clock(duration / 2)}</span><span>{clock(duration)}</span></div>
    </div>
  );
}

function Pedal({ label, value, kind }: { label: string; value: number; kind: "throttle" | "brake" }) {
  const percentage = Math.round(value * 100);
  return (
    <div className={`pedal ${kind}`}>
      <div className="pedal-label"><span>{label}</span><strong>{percentage}%</strong></div>
      <meter min="0" max="100" value={percentage} aria-label={label} />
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

function ReplayPlayer({ replay, run }: { replay: Replay; run: Run }) {
  const [rate, setRate] = useState(10);
  const duration = run.frames.at(-1)![0];
  const { time, playing, playPause, stop, rewind, seek } = usePlayback(duration, rate);
  const frame = getFrame(run.frames, replay.dt, time);
  const finished = time >= duration;
  const outcome = run.outcome === "lap_complete" ? "Lap complete" : run.outcome === "off_track" ? "Off track" : "Time limit";
  const distance = Math.max(0, frame[7]) / 1000;
  const playingLabel = playing ? "Pause" : "Play";
  return (
    <section className="workbench" aria-label="Replay player">
      <div className="replay-grid">
        <section className="circuit-panel">
          <div className="panel-heading">
            <h2>{replay.name}</h2>
            <span className="panel-meta">{(replay.lengthM / 1000).toFixed(3)} km</span>
          </div>
          <Circuit replay={replay} run={run} frame={frame} />
        </section>
        <section className="telemetry-panel" aria-label="Vehicle telemetry">
          <div className="panel-heading"><h2>Vehicle <em>Telemetry</em></h2></div>
          <div className="telemetry-body">
            <div className="stats">
              <div><span>Speed</span><strong>{Math.round(frame[4] * 3.6)} <small>km/h</small></strong></div>
              <div><span>Distance</span><strong>{distance.toFixed(2)} <small>km</small></strong></div>
            </div>
            <div className="pedals">
              <Pedal label="Accelerator" value={frame[5]} kind="throttle" />
              <Pedal label="Brake" value={frame[6]} kind="brake" />
            </div>
            <div className="telemetry-title">Pedal commands <span>0–100%</span></div>
            <PedalTrace frames={run.frames} time={time} duration={duration} />
            <div className="replay-status" role="status">
              <span>{finished ? outcome : playing ? "Playing" : time === 0 ? "Ready" : "Paused"}</span>
              {finished && run.lapTime !== null && <strong>{run.lapTime.toFixed(3)} s</strong>}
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

export function App() {
  const [catalog, setCatalog] = useState<CatalogEntry[]>([]);
  const [trackId, setTrackId] = useState("");
  const [replay, setReplay] = useState<Replay | null>(null);
  const [runKey, setRunKey] = useState("agent");
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const selection = catalog.find((entry) => entry.id === trackId);

  useEffect(() => {
    const request = new AbortController();
    loadJson<{ tracks: CatalogEntry[] }>("manifest.json", request.signal).then(({ tracks }) => {
      if (!tracks.length) throw new Error("No replays are available");
      if (request.signal.aborted) return;
      setCatalog(tracks);
      setTrackId((current) => tracks.some((track) => track.id === current) ? current : tracks[0].id);
    }).catch((reason: unknown) => {
      if (!request.signal.aborted) setError(reason instanceof Error ? reason.message : "Unable to load the replay catalog");
    });
    return () => request.abort();
  }, [attempt]);

  useEffect(() => {
    if (!selection) return;
    const request = new AbortController();
    loadJson<Replay>(selection.file, request.signal).then((result) => {
      if (result.schemaVersion !== 1 || result.trackId !== selection.id ||
          !result.runs.agent || Object.values(result.runs).some(({ frames }) => frames.length < 2)) {
        throw new Error("Replay format is unsupported");
      }
      if (!request.signal.aborted) setReplay(result);
    }).catch((reason: unknown) => {
      if (!request.signal.aborted) setError(reason instanceof Error ? reason.message : "Unable to load replay");
    });
    return () => request.abort();
  }, [selection, attempt]);

  const active = replay?.trackId === trackId ? replay : null;
  const run = active?.runs[runKey];

  return (
    <>
      <header className="pit-bar">
        <div className="shell pit-bar-inner">
          <span><span className="pit-slashes" aria-hidden="true">//</span> OptiLine</span>
          <span>Simulation replay</span>
        </div>
      </header>
      <main className="shell">
        <div className="masthead">
          <div>
            <div className="eyebrow"><span className="checker" aria-hidden="true" /> Replay viewer</div>
            <h1>Race <em>Replay.</em></h1>
          </div>
          <div className="session-meta">
            {active && <><span>Seed <strong>{active.seed}</strong></span><span>Sample <strong>{active.dt.toFixed(1)} s</strong></span></>}
          </div>
        </div>
        <div className="selectors">
          <label>Circuit
            <select value={trackId} disabled={!catalog.length} onChange={(event) => {
              setError("");
              setReplay(null);
              setTrackId(event.target.value);
            }}>
              {catalog.map((entry) => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
            </select>
          </label>
          <label>Driver
            <select value={runKey} disabled={!active} onChange={(event) => setRunKey(event.target.value)}>
              {Object.entries(active?.runs ?? {}).map(([key, value]) => <option key={key} value={key}>{value.label}</option>)}
            </select>
          </label>
          {run && <div className="cap-label">Speed cap <strong>{run.speedCapMps} m/s</strong></div>}
        </div>
        {active && run ? <ReplayPlayer key={`${active.trackId}:${runKey}`} replay={active} run={run} /> :
          <div className="load-state" role={error ? "alert" : "status"}>
            {error || "Loading recorded telemetry…"}
            {error && <button onClick={() => { setError(""); setAttempt((value) => value + 1); }}>Try again</button>}
          </div>}
        <footer className="page-footer">OptiLine simulation <span>Recorded vehicle commands</span></footer>
      </main>
    </>
  );
}
