import { useMemo, useState } from "react";
import type { Frame, Replay, Run } from "./ReplayPlayer";
import { analyzeRacingLine, type CornerWindow, type PathSample, type Point, type RunKey } from "./racingLine";
import { formatSpeed } from "./speed";
import { VehicleMarker } from "./VehicleMarker";

const width = 760;
const height = 390;
const followWidthM = 270;
const fullTrackSelection = "full-track";
const incidentSelection = "incident";

function svgPath(points: readonly Point[]) {
  return points.map(([x, y], index) => `${index ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)}`).join(" ");
}

function closestSample(samples: readonly PathSample[], target: number, field: "distanceM" | "timeS") {
  if (!samples.length) return undefined;
  if (field === "distanceM") return samples.reduce((best, sample) =>
    Math.abs(sample.distanceM - target) < Math.abs(best.distanceM - target) ? sample : best);
  let lo = 0;
  let hi = samples.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid][field] < target) lo = mid + 1;
    else hi = mid;
  }
  const before = samples[lo - 1];
  const after = samples[lo];
  return before && target - before[field] <= after[field] - target ? before : after;
}

function camera(centerX: number, centerY: number, boxWidth: number) {
  const boxHeight = boxWidth * height / width;
  const left = centerX - boxWidth / 2;
  const top = centerY - boxHeight / 2;
  return { left, top, right: left + boxWidth, bottom: top + boxHeight,
    viewBox: `${left} ${top} ${boxWidth} ${boxHeight}`, markerScale: boxWidth / width };
}

function turnViewport(corner: CornerWindow, project: (x: number, y: number) => Point) {
  const { minX, maxX, minY, maxY } = corner.bounds;
  const [left, top] = project(minX, maxY);
  const [right, bottom] = project(maxX, minY);
  const boxWidth = Math.max(26, (right - left) * 1.12, (bottom - top) * 1.12 * width / height);
  return camera((left + right) / 2, (top + bottom) / 2, boxWidth);
}

function containsDistance(corner: CornerWindow, distance: number, trackLength: number) {
  const wrap = (value: number) => ((value % trackLength) + trackLength) % trackLength;
  return wrap(distance - corner.startDistanceM) <= wrap(corner.endDistanceM - corner.startDistanceM);
}

function nearestCornerAt(corners: CornerWindow[], distance: number, length: number) {
  const distanceToPoint = (point: number) => {
    const delta = Math.abs((point - distance) % length);
    return Math.min(delta, length - delta);
  };
  const distanceToCorner = (turn: CornerWindow) => Math.min(distanceToPoint(turn.startDistanceM), distanceToPoint(turn.endDistanceM));
  return corners.find((turn) => containsDistance(turn, distance, length))
    ?? corners.reduce<CornerWindow | undefined>((best, turn) =>
      !best || distanceToCorner(turn) < distanceToCorner(best) ? turn : best, undefined);
}

function OffsetChart({ primary, alternate, trackLength, current, corner, onDistance }: {
  primary: PathSample[]; alternate?: PathSample[]; trackLength: number; current?: PathSample;
  corner?: CornerWindow; onDistance: (distance: number) => void;
}) {
  const plot = useMemo(() => {
    const extent = ({ leftEdgeM, rightEdgeM, lateralOffsetM }: PathSample) => Math.max(leftEdgeM, rightEdgeM, Math.abs(lateralOffsetM));
    const edgeLimit = Math.max(1, ...primary.map(extent), ...(alternate ?? []).map(extent));
    const x = (distanceM: number) => 8 + (width - 16) * Math.max(0, Math.min(1, distanceM / trackLength));
    const y = (offset: number) => 36 - 26 * offset / edgeLimit;
    const series = (samples: readonly PathSample[], offset: (s: PathSample) => number) => svgPath(samples.map((sample) => [x(sample.distanceM), y(offset(sample))]));
    const reference = !alternate || primary.length >= alternate.length ? primary : alternate;
    return {
      x, y,
      left: series(reference, (sample) => sample.leftEdgeM), right: series(reference, (sample) => -sample.rightEdgeM),
      a: series(primary, (sample) => sample.lateralOffsetM),
      b: alternate && series(alternate, (sample) => sample.lateralOffsetM),
    };
  }, [primary, alternate, trackLength]);
  return (
    <div className="line-offset">
      <div className="line-offset-heading">
        <span>Across the track</span>
        {current && <span>{Math.abs(current.lateralOffsetM) < 0.05 ? "On centreline" : `${Math.abs(current.lateralOffsetM).toFixed(1)} m ${current.lateralOffsetM > 0 ? "left" : "right"} of centre`}</span>}
      </div>
      <div className="line-offset-plot">
        <div className="line-offset-sides" aria-hidden="true"><span>Left edge</span><span>Right edge</span></div>
        <svg viewBox={`0 0 ${width} 72`} role="img" aria-label="Driven line offset by lap distance. Left edge above, right edge below."
        preserveAspectRatio="none" onClick={(event) => {
          const rect = event.currentTarget.getBoundingClientRect();
          const fraction = (event.clientX - rect.left) / rect.width;
          onDistance(trackLength * Math.max(0, Math.min(1, (fraction * width - 8) / (width - 16))));
        }}>
        {corner && (corner.endDistanceM < corner.startDistanceM
          ? [[corner.startDistanceM, trackLength], [0, corner.endDistanceM]]
          : [[corner.startDistanceM, corner.endDistanceM]]).map(([start, end]) => (
          <rect key={start} x={plot.x(start)} y="6" width={Math.max(1, plot.x(end) - plot.x(start))} height="60" className="line-offset-selected" />
        ))}
        <line x1="8" x2={width - 8} y1="36" y2="36" className="line-offset-centre" />
        <path d={plot.left} className="line-offset-edge" />
        <path d={plot.right} className="line-offset-edge" />
        <path d={plot.a} className="line-offset-run" />
        {plot.b && <path d={plot.b} className="line-offset-run alternate" />}
        {current && <>
          <line x1={plot.x(current.distanceM)} x2={plot.x(current.distanceM)} y1="3" y2="69" className="line-offset-cursor" />
          <circle cx={plot.x(current.distanceM)} cy={plot.y(current.lateralOffsetM)} r="2.7" className="line-offset-dot" />
        </>}
        </svg>
      </div>
      <div className="line-offset-axis"><span>Start</span><span>{(trackLength / 1000).toFixed(2)} km</span></div>
    </div>
  );
}

export function RacingLineMap({ replay, run, frame, otherRun, otherFrame, focus, lapDelta, matchDistance, onMatchDistance, onSeek }: {
  replay: Replay; run: Run; frame: Frame; otherRun?: Run; otherFrame?: Frame;
  focus: RunKey; lapDelta: number | null; matchDistance: boolean;
  onMatchDistance: (value: boolean) => void; onSeek: (time: number, source: RunKey) => void;
}) {
  const [selection, setSelection] = useState("");
  const [hoveredTurn, setHoveredTurn] = useState<number | null>(null);
  const analysis = useMemo(() => analyzeRacingLine(replay, { a: run, b: otherRun }), [replay, run, otherRun]);
  const fullTrack = selection === fullTrackSelection;
  const corner = analysis.corners.find((value) => String(value.index) === selection);
  const activeRun = focus === "b" && otherRun ? otherRun : run;
  const activeFrame = focus === "b" && otherFrame ? otherFrame : frame;
  const activeLine = analysis.lineByRun[focus] ?? analysis.lineByRun.a ?? [];
  const current = closestSample(activeLine, activeFrame[0], "timeS");
  const currentTurn = analysis.corners.find((turn) => containsDistance(turn, activeFrame[7], analysis.trackLengthM));
  const displayedTurn = corner ?? currentTurn;
  const incidentFrame = activeRun.outcome === "off_track" ? activeRun.frames.at(-1) : undefined;
  const incidentSample = incidentFrame
    ? closestSample(activeLine, incidentFrame[0], "timeS")
    : undefined;
  const incident = activeRun.incident;
  const incidentMode = selection === incidentSelection && incidentFrame !== undefined;
  const incidentBrake = incident?.brakePct ?? (incidentFrame?.[6] ?? 0) * 100;
  const incidentTyreUse = incident?.tyreUsePct
    ?? (incidentFrame?.[8] === undefined ? undefined : incidentFrame[8] * 100);
  const incidentTurn = incidentSample && nearestCornerAt(analysis.corners, incidentSample.distanceM, analysis.trackLengthM);
  let incidentHint = "Compare the driven lines here and try a lower speed target through this section.";
  if (incident && incident.speedKmh > incident.targetSpeedKmh + 5) {
    incidentHint = "The driver was above its target speed here. Try an earlier brake preview or let corner learning try a lower target.";
  } else if ((incidentTyreUse ?? 0) >= 95) {
    incidentHint = incidentBrake >= 5
      ? "The tyres were near the grip limit while braking. Try slowing earlier in the approach."
      : "The tyres were near the grip limit. Try a lower target speed through this turn.";
  } else if ((incident?.steeringPct ?? 0) >= 90) {
    incidentHint = "The steering command was near full lock. Compare the steering preview and the driven line here.";
  }
  const cornerSamples = displayedTurn?.samplesByRun[focus];
  const cornerMetrics = (key: RunKey) => {
    if (!displayedTurn) return undefined;
    const samples = displayedTurn.samplesByRun[key] ?? [];
    if (!samples.length) return { samples, complete: false, minimum: undefined, apexSample: undefined };
    const span = ((displayedTurn.endDistanceM - displayedTurn.startDistanceM) + analysis.trackLengthM) % analysis.trackLengthM;
    const reachedEnd = samples.some((sample) => {
      const relative = ((sample.distanceM - displayedTurn.startDistanceM) % analysis.trackLengthM + analysis.trackLengthM) % analysis.trackLengthM;
      return relative >= span - Math.max(2, analysis.trackLengthM / Math.max(1, samples.length));
    });
    const targetRun = key === "a" ? run : otherRun;
    const complete = Boolean(targetRun && (targetRun.outcome === "lap_complete" || reachedEnd));
    return {
      samples, complete,
      minimum: samples.reduce((best, sample) => sample.speedMps < best.speedMps ? sample : best),
      apexSample: displayedTurn.apexByRun[key],
    };
  };
  const cornerRunKeys: RunKey[] = otherRun ? ["a", "b"] : [focus];
  const focusedTurnComplete = cornerMetrics(focus)?.complete ?? false;
  const mesh = useMemo(() => {
    const { outer, inner, gate } = replay.track;
    const xs = outer.map(([x]) => x);
    const ys = outer.map(([, y]) => y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const scale = Math.min((width - 88) / (maxX - minX), (height - 66) / (maxY - minY));
    const project = (x: number, y: number): Point => [width / 2 + (x - (minX + maxX) / 2) * scale, height / 2 - (y - (minY + maxY) / 2) * scale];
    const path = (points: readonly Point[]) => svgPath(points.map(([x, y]) => project(x, y)));
    return {
      project, scale, course: `${path(outer)}Z ${path(inner)}Z`, gate: gate.line.map(([x, y]) => project(x, y)),
      a: path(run.frames.map(([, x, y]) => [x, y])), b: otherRun && path(otherRun.frames.map(([, x, y]) => [x, y])),
      zones: analysis.corners.map((turn) => {
        const { minX, maxX, minY, maxY } = turn.bounds;
        const [left, top] = project(minX, maxY);
        const [right, bottom] = project(maxX, minY);
        return { turn, left, top, right, bottom, path: `${path(turn.surface)}Z` };
      }),
    };
  }, [replay, run, otherRun, analysis.corners]);
  const followDistance = Math.max(8, Math.min(32, activeFrame[4] * 0.7));
  const [cameraX, cameraY] = mesh.project(activeFrame[1] + followDistance * Math.cos(activeFrame[3]),
    activeFrame[2] + followDistance * Math.sin(activeFrame[3]));
  const view = incidentMode && incidentFrame ? camera(...mesh.project(incidentFrame[1], incidentFrame[2]), 145 * mesh.scale)
    : corner ? turnViewport(corner, mesh.project)
    : fullTrack ? camera(width / 2, height / 2, width) : camera(cameraX, cameraY, followWidthM * mesh.scale);
  const viewLabel = incidentMode ? `${replay.name} off-track close-up` : corner ? `${corner.label} driven line and apex markers`
    : fullTrack ? `${replay.name} full track and driven line` : `${replay.name} lap close-up following the car`;
  const visibleZones = mesh.zones.filter(({ left, top, right, bottom }) =>
    right >= view.left && left <= view.right && bottom >= view.top && top <= view.bottom);
  const caption = visibleZones.find(({ turn }) => turn.index === hoveredTurn)?.turn ?? displayedTurn;
  const selectCorner = (value: string) => {
    setSelection(value);
    setHoveredTurn(null);
    const selected = analysis.corners.find(({ index }) => String(index) === value);
    const sample = selected?.apexByRun[focus] ?? selected?.samplesByRun[focus]?.[0];
    if (sample) onSeek(sample.timeS, focus);
  };
  const markersClose = otherFrame && Math.hypot(frame[1] - otherFrame[1], frame[2] - otherFrame[2])
    * mesh.scale < 22 * view.markerScale;
  const marker = (sample: Frame, key: RunKey) => {
    const [x, y] = mesh.project(sample[1], sample[2]);
    return <g transform={`translate(${x} ${y}) rotate(${-sample[3] * 180 / Math.PI}) scale(${view.markerScale})`}>
      {markersClose && key !== focus && <ellipse rx="15" ry="10" strokeWidth="2.5"
        fill="none" stroke={key === "b" ? "#66acd6" : "#ff493e"} />}
      <VehicleMarker carId={key === "b" ? otherRun?.carId : run.carId} color={key === "b" ? "#66acd6" : "#ff493e"} />
    </g>;
  };
  const pathApex = (runKey: RunKey) => {
    const sample = displayedTurn?.apexByRun[runKey];
    if (!sample) return null;
    const [x, y] = mesh.project(sample.x, sample.y);
    const shift = runKey === "a" ? -13 : 19;
    const edge = sample.insideEdgePoint && mesh.project(...sample.insideEdgePoint);
    return <g className={`line-apex${runKey === "b" ? " alternate" : ""}`}>
      {edge && <line x1={x} y1={y} x2={edge[0]} y2={edge[1]} className="line-apex-clearance" />}
      <g transform={`translate(${x} ${y}) scale(${view.markerScale})`}>
        <path d="M 0 -8 L 8 0 L 0 8 L -8 0 Z" />
        <text x="8" y={shift}>{otherRun ? `${runKey.toUpperCase()} apex` : "Apex"}</text>
      </g>
    </g>;
  };
  const inspectIncident = () => {
    if (!incidentFrame) return;
    setSelection(incidentSelection);
    setHoveredTurn(null);
    onSeek(incidentFrame[0], focus);
  };
  const [a, b] = mesh.gate;
  return (
    <>
      <div className="line-controls">
        <span>Driven line</span>
        {otherRun && <label className="line-sync"><input type="checkbox" checked={matchDistance} onChange={(event) => onMatchDistance(event.target.checked)} /> Match distance</label>}
        <label>View
          <select value={selection === incidentSelection && !incidentMode ? "" : selection} onChange={(event) => {
            if (event.target.value === incidentSelection) inspectIncident();
            else selectCorner(event.target.value);
          }}>
            <option value="">Follow lap</option>
            <option value={fullTrackSelection}>Full track</option>
            {incidentFrame && <option value={incidentSelection}>Track exit</option>}
            {analysis.corners.map(({ index, label, direction }) => <option key={index} value={String(index)}>{label} · {direction}</option>)}
          </select>
        </label>
      </div>
      <div className={`map line-map${fullTrack ? " line-map-overview" : ""}`}>
        <svg viewBox={view.viewBox} role="group" aria-label={viewLabel}>
          <path d={mesh.course} className="course" fillRule={replay.trackId === "japan" ? "nonzero" : "evenodd"} />
          {visibleZones.map(({ turn, path }) => (
            <path key={turn.index} className="line-turn-zone" d={path} fillRule="evenodd" role="button" tabIndex={0}
              aria-label={`Zoom to ${turn.label} · ${turn.direction}`}
              onPointerEnter={() => setHoveredTurn(turn.index)} onPointerLeave={() => setHoveredTurn(null)}
              onFocus={() => setHoveredTurn(turn.index)} onBlur={() => setHoveredTurn(null)}
              onClick={() => selectCorner(String(turn.index))} onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  selectCorner(String(turn.index));
                }
              }} />
          ))}
          <path d={mesh.a} className="line-full" />
          {mesh.b && <path d={mesh.b} className="line-full alternate" />}
          <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} className="line-gate" />
          {displayedTurn && <>
            {(focusedTurnComplete ? ["entry", "exit"] : ["entry"]).map((point) => {
              const sample = point === "entry" ? cornerSamples?.[0] : cornerSamples?.at(-1);
              const [x, y] = sample ? mesh.project(sample.x, sample.y) : mesh.project(...(point === "entry" ? displayedTurn.entry : displayedTurn.exit));
              return <g key={point} className="line-endpoint" transform={`translate(${x} ${y}) scale(${view.markerScale})`}>
                <path d="M -3 3 L 3 -3" /><text x="8" y="-8">{point}</text>
              </g>;
            })}
            {pathApex(focus === "b" ? "a" : "b")}{pathApex(focus)}
          </>}
          <g className="vehicle-markers">
            {focus === "b" ? <>{marker(frame, "a")}{otherFrame && marker(otherFrame, "b")}</> : <>{otherFrame && marker(otherFrame, "b")}{marker(frame, "a")}</>}
          </g>
          {incidentFrame && (() => {
            const [x, y] = mesh.project(incidentFrame[1], incidentFrame[2]);
            return <g className="line-incident-marker" transform={`translate(${x} ${y}) scale(${view.markerScale})`}>
              <circle r="8" />
              <path d="M -4 -4 L 4 4 M 4 -4 L -4 4" />
            </g>;
          })()}
        </svg>
        {caption && <div className="line-corner-caption">{caption.label} · {caption.direction}</div>}
        {lapDelta !== null && <div className={`map-delta${lapDelta < -0.0005 ? " ahead" : lapDelta > 0.0005 ? " behind" : ""}`} role="group" aria-label="Lap delta, run B versus run A">
          <span>Lap delta · B vs A</span>
          <strong>{Math.abs(lapDelta) < 0.0005 ? "0.000" : `${lapDelta > 0 ? "+" : "−"}${Math.abs(lapDelta).toFixed(3)}`}&nbsp;s</strong>
        </div>}
        <div className="map-legend">
          <span className="car-key" /> {otherRun ? run.label : "Driven line"}
          {otherRun && <><span className="car-key alternate" /> {otherRun.label}</>}
          {!corner && <><span className="gate-key" /> Start/finish</>}
        </div>
      </div>
      {incidentFrame && incidentSample && <section className="line-incident" aria-label="Off-track diagnostic">
        <div>
          <strong>Off track recorded</strong>
          <span>{((activeRun.incident?.distanceM ?? incidentSample.distanceM) / 1000).toFixed(2)} km · {incidentTurn ? `${incidentTurn.label} · ${incidentTurn.direction}` : activeRun.incident?.cornerName ?? "between mapped turns"}</span>
        </div>
        <p>
          {incident ? `${incident.speedKmh.toFixed(0)} km/h · target ${incident.targetSpeedKmh.toFixed(0)} km/h` : formatSpeed(incidentSample.speedMps)}
          {" · "}{Math.round(incidentBrake)}% brake
          {incident && ` · ${Math.round(incident.steeringPct)}% steering`}
          {incidentTyreUse !== undefined && ` · ${Math.round(incidentTyreUse)}% tyre grip used`}
        </p>
        <button type="button" onClick={inspectIncident}>Inspect track exit</button>
        <small>{incidentHint}</small>
      </section>}
      {corner && <div className="corner-readout">
        <div className="corner-readout-heading"><strong>{corner.label} corner speeds</strong><span>Measured from this replay</span></div>
        <div className={`corner-run-grid${otherRun ? " has-alternate" : ""}`}>
          {cornerRunKeys.map((key) => {
            const metrics = cornerMetrics(key);
            const label = key === "a" ? run.label : otherRun?.label ?? "Run B";
            const measuredApex = metrics?.apexSample;
            return <section className={`corner-run${key === "b" ? " alternate" : ""}`} key={key} aria-label={`${label} corner speed analysis`}>
              <header><strong>{label}</strong><span>{metrics?.complete ? "Turn complete" : "Incomplete turn"}</span></header>
              {metrics?.samples.length ? <dl>
                <div><dt>Entry</dt><dd>{formatSpeed(metrics.samples[0].speedMps)}</dd></div>
                <div><dt>Minimum</dt><dd>{metrics.minimum
                  ? <button type="button" onClick={() => onSeek(metrics.minimum!.timeS, key)} title="Scrub to minimum recorded corner speed">{formatSpeed(metrics.minimum.speedMps)}</button>
                  : "—"}</dd></div>
                <div><dt>Measured apex</dt><dd>{measuredApex
                  ? <button type="button" onClick={() => onSeek(measuredApex.timeS, key)} title="Scrub to the measured apex">{formatSpeed(measuredApex.speedMps)}</button>
                  : "—"}</dd></div>
                <div><dt>Exit</dt><dd>{metrics.complete ? formatSpeed(metrics.samples.at(-1)!.speedMps) : "—"}</dd></div>
              </dl> : <p>No samples recorded in this turn.</p>}
              {!metrics?.complete && <p className="corner-incomplete">Exit speed unavailable · lap ended before turn exit.</p>}
              {measuredApex && key === focus && <p>At the apex · {Math.round(measuredApex.brake * 100)}% brake{measuredApex.insideClearanceM !== undefined && ` · ${measuredApex.insideClearanceM.toFixed(1)} m from the inside edge`}</p>}
            </section>;
          })}
        </div>
      </div>}
      {analysis.lineByRun.a?.length ? <OffsetChart primary={analysis.lineByRun.a} alternate={analysis.lineByRun.b}
        trackLength={analysis.trackLengthM} current={current} corner={corner} onDistance={(distance) => {
          const sample = closestSample(activeLine, distance, "distanceM");
          if (sample) onSeek(sample.timeS, focus);
        }} /> : null}
    </>
  );
}
