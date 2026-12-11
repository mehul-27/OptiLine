import { useEffect, useMemo, useRef, useState } from "react";
import type { Frame, Replay, Run } from "./ReplayPlayer";
import type { CameraMode } from "./replayCamera";
import type { LineMode, Shot, createScene } from "./replayScene";
import { formatLapTime } from "./speed";

type Props = {
  replay: Replay; run: Run; comparison?: Run; primary: Frame; secondary?: Frame;
  focus: "a" | "b"; delta: number | null; match: boolean; onMatch: (value: boolean) => void;
  onFocus: (key: "a" | "b") => void; onExit: () => void;
};

function Locator({ track, a, b }: { track: Replay["track"]; a: Frame; b?: Frame }) {
  const view = useMemo(() => {
    const xs = track.inner.map(p => p[0]), ys = track.inner.map(p => -p[1]);
    const left = Math.min(...xs), top = Math.min(...ys);
    const w = Math.max(...xs) - left, h = Math.max(...ys) - top;
    const size = Math.max(w / 150, h / 86, 0.01);
    return { box: [left - 10 * size, top - 10 * size, w + 20 * size, h + 20 * size].join(" "),
      path: track.inner.map(([x,y]) => x + "," + -y).join(" "), size };
  }, [track]);
  return <svg className="shot-location" aria-label="Lap position" viewBox={view.box}>
    <polygon fill="none" stroke="#f2ece0" strokeWidth={view.size * 2.3} points={view.path} />
    {b && <circle cx={b[1]} cy={-b[2]} r={view.size * 6} fill="#4cbdff" stroke="white" strokeWidth={view.size} />}
    <circle cx={a[1]} cy={-a[2]} r={view.size * 5} fill="#ff4836" stroke="white" strokeWidth={view.size} />
  </svg>;
}

export function ReplayTheatre({ replay, run, comparison, primary, secondary, focus, delta, match, onMatch, onFocus, onExit }: Props) {
  const [camera, setCamera] = useState<CameraMode>("Chase");
  const [lines, setLines] = useState<LineMode>("Inputs");
  const [orbit, setOrbit] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [status, setStatus] = useState<"loading" | "ready" | "failed">("loading");
  const canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef(0);
  const scene = useRef<ReturnType<typeof createScene> | null>(null);
  const active = focus === "b" && secondary ? secondary : primary;
  useEffect(() => {
    const node = canvas.current;
    if (!node) return;
    setStatus("loading");
    let cancelled = false;
    function fail() { if (!cancelled) setStatus("failed"); }
    node.addEventListener("webglcontextlost", fail);
    import("./replayScene").then(({ createScene }) => {
      if (cancelled) return;
      scene.current = createScene(node, replay, run, comparison);
      setStatus("ready");
    }).catch(fail);
    return () => {
      cancelled = true;
      node.removeEventListener("webglcontextlost", fail);
      scene.current?.dispose();
      scene.current = null;
    };
  }, [replay, run, comparison, status === "failed"]);

  useEffect(() => {
    if (status !== "ready") return;
    const shot: Shot = { primary, secondary, focus, camera, lines, orbit, zoom };
    try { scene.current?.draw(shot); } catch { setStatus("failed"); }
  }, [primary, secondary, focus, camera, lines, orbit, zoom, status]);

  if (status === "failed") return <div className="load-state" role="alert">
    <p>3D couldn’t start. Check WebGL 2 and hardware acceleration, or continue on the map.</p>
    <button type="button" onClick={onExit}>Return to 2D map</button>
  </div>;
  return <div className="theatre">
    <div className="shot-choices">
      <div role="group" aria-label="Camera">
        {(["Chase", "Trackside", "Drone"] as const).map(mode =>
          <button type="button" key={mode} aria-pressed={camera === mode} onClick={() => {
            setCamera(mode); setOrbit(0); setZoom(1);
          }}>{mode}</button>)}
      </div>
      <label>Line <select value={lines} onChange={e => setLines(e.target.value as LineMode)}>
        <option>Inputs</option><option>Drivers</option><option>Off</option>
      </select></label>
      {comparison && <label><input type="checkbox" checked={match} onChange={e => onMatch(e.target.checked)} /> Match distance</label>}
    </div>
    <div className="shot-window">
      <canvas ref={canvas} aria-label={camera + " camera at " + replay.name}
        className={camera === "Trackside" ? "" : "orbit-camera"}
        onPointerDown={e => {
          if (camera === "Trackside") return;
          drag.current = e.clientX;
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={e => {
          if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
          const change = (e.clientX - drag.current) * 0.012;
          drag.current = e.clientX;
          setOrbit(value => value + change);
        }} />
      {status === "loading" && <span className="shot-loading" role="status">Preparing circuit…</span>}
      <div className="shot-timing">
        <span>{formatLapTime(active[0])}</span>
        {delta !== null && <span>B − A {delta > 0 ? "+" : ""}{delta.toFixed(3)} s</span>}
      </div>
      <Locator track={replay.track} a={primary} b={secondary} />
      <div className="shot-speed">
        <strong>{Math.round(active[4] * 3.6)}</strong> km/h
        {active[20] && <b>G{active[20]}</b>}
        <div><i style={{width: active[5] * 100 + "%"}} /></div>
        <div><i style={{width: active[6] * 100 + "%"}} /></div>
      </div>
      <div className="shot-zoom">
        <button type="button" aria-label="Zoom in" onClick={() => setZoom(z => Math.max(0.6, z / 1.2))}>+</button>
        <button type="button" aria-label="Zoom out" onClick={() => setZoom(z => Math.min(2, z * 1.2))}>−</button>
        <button type="button" onClick={() => { setZoom(1); setOrbit(0); }}>Reset</button>
      </div>
    </div>
    <div className="shot-caption">
      {comparison && <div role="group" aria-label="Follow driver">
        {(["a","b"] as const).map(key => <button key={key} type="button" aria-pressed={focus === key} onClick={() => onFocus(key)}>Follow {key.toUpperCase()}</button>)}
      </div>}
      {lines === "Inputs" && <div className="shot-key"><span>Throttle</span><span>Brake</span><span>Coast</span></div>}
      {lines === "Drivers" && <span>{comparison ? "A · Red / B · Blue" : "Driven line"}</span>}
      <span>{camera === "Trackside" ? "Automatic camera cuts" : "Drag to orbit"}</span>
    </div>
  </div>;
}
