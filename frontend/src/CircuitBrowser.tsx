import { useEffect, useRef, useState } from "react";
import { SANDBOX_TRACKS, type SandboxTrack } from "./sandboxTracks";
import type { SandboxFixture } from "./sandboxSimulation";
import { traceCircuit } from "./traceCircuit";

type Props = {
  track: SandboxTrack;
  fixture: SandboxFixture | null;
  onChange: (track: SandboxTrack) => void;
  disabled: boolean;
};
type Outline = { path: string; km: string };
const number = (round?: number) => round ? String(round).padStart(2, "0") : "—";
const normalize = (s: string) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

function TrackDrawing({ path, full = false }: { path: string; full?: boolean }) {
  return <svg className="track-drawing" viewBox="0 0 320 160" aria-hidden="true" fill="none" strokeLinejoin="round" strokeLinecap="round">
    <path d={path} stroke="currentColor" strokeWidth={full ? 3.2 : 6} />
    {full && <>
      <path className="circuit-highlight" d={path} stroke="#ff4b37" strokeWidth="3.6" pathLength="100" strokeDasharray="20 80" />
      <path d={path.split("L")[0] + "h0.01"} stroke="#ffcf69" strokeWidth="7" />
    </>}
  </svg>;
}

export function CircuitBrowser({ track, fixture, onChange, disabled }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [filter, setFilter] = useState("");
  const [outlines, setOutlines] = useState<Record<string, Outline>>({});
  const [open, setOpen] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${import.meta.env.BASE_URL}circuits/outlines.json`, { signal: controller.signal })
      .then(r => r.ok ? r.json() : {}).then(setOutlines).catch(() => {});
    return () => controller.abort();
  }, []);
  const index = SANDBOX_TRACKS.indexOf(track);
  const step = (n: number) => onChange(SANDBOX_TRACKS[(index + n + SANDBOX_TRACKS.length) % SANDBOX_TRACKS.length]);
  const path = outlines[track.id]?.path ?? (fixture ? traceCircuit(fixture.centerline.points) : "");
  const length = fixture?.baselinePath.samples.at(-1)?.s;
  const matches = SANDBOX_TRACKS.filter(t =>
    /^\d+$/.test(filter.trim())
      ? t.round === Number(filter)
      : normalize([t.country, t.venue, t.name, t.id, "R" + number(t.round)].join(" ")).includes(normalize(filter.trim())));
  return <>
    <section className="circuit-hero" aria-label="Selected circuit">
      <div className="circuit-info">
        <div className="eyebrow"><span className="checker" aria-hidden="true" />
          {track.round ? `2026 season   /   Round ${number(track.round)}` : "Test session"}
        </div>
        <h1>{track.name}<em>.</em></h1>
        <div className="circuit-meta"><strong>{track.country}</strong><span>{length ? (length / 1000).toFixed(3) : outlines[track.id]?.km ?? "—"} km</span><span>{track.file && !track.round ? "Test layout" : "Mapped layout"}</span></div>
        <div className="circuit-buttons">
          <button type="button" disabled={disabled} onClick={() => { setFilter(""); setOpen(true); dialog.current?.showModal(); dialog.current?.scrollTo(0, 0); }}>
            <svg width="15" height="15" viewBox="0 0 15 15" aria-hidden="true" fill="currentColor"><path d="M0 0h6v6H0zM9 0h6v6H9zM0 9h6v6H0zM9 9h6v6H9z"/></svg>
            Browse circuits
          </button>
          {[-1, 1].map(n => <button type="button" key={n} disabled={disabled} aria-label={n < 0 ? "Previous circuit" : "Next circuit"} onClick={() => step(n)}>
            <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M2 9h14m-6-6 6 6-6 6" transform={n < 0 ? "rotate(180 9 9)" : undefined} stroke="currentColor" strokeWidth="1.7" fill="none"/></svg>
          </button>)}
        </div>
      </div>
      <div className="circuit-print">
        <span className="plate-id">{track.round ? number(track.round) : "T"}</span>
        {path && <TrackDrawing key={track.id} path={path} full />}
        <span className="plate-venue">{track.venue}</span><span className="plate-start">Start / finish</span>
      </div>
    </section>
    <dialog className="circuit-picker" ref={dialog} aria-labelledby="circuit-title" onClose={() => setOpen(false)}
      onClick={e => { if (e.target === dialog.current) dialog.current.close(); }}>
      {open && <div>
        <header><h2 id="circuit-title">Choose a <em>circuit</em></h2>
          <button type="button" aria-label="Close circuit browser" onClick={() => dialog.current?.close()}>×</button>
          <input autoFocus type="search" aria-label="Search circuits" placeholder="Search by circuit, country or round" value={filter} onChange={e => setFilter(e.target.value)} />
        </header>
        {matches.length === 0 && <p role="status">No matching circuits. Try a circuit name or country.</p>}
        {[true, false].map(season => {
          const list = matches.filter(t => Boolean(t.round) === season);
          return list.length > 0 && <section key={String(season)}>
            <h3>{season ? "2026 race calendar" : "Extra circuits & test courses"} <span>{list.length}</span></h3>
            <div className="circuit-grid">{list.map(t =>
              <button key={t.id} type="button" aria-pressed={track === t} onClick={() => {
                if (track !== t) onChange(t);
                dialog.current?.close();
              }}>
                <span>{t.round ? `R${number(t.round)} · ` : ""}{t.country}</span>
                {outlines[t.id] && <TrackDrawing path={outlines[t.id].path} />}
                <strong>{t.name}</strong>{outlines[t.id] && <small>{outlines[t.id].km} km</small>}
              </button>)}</div>
          </section>;
        })}
        <p>Layouts are approximations. Widths, timing lines and layout versions may differ from race conditions. <a href="https://www.formula1.com/en/racing/2026" target="_blank" rel="noreferrer">Official calendar ↗</a><br />
          Maps by <a href="https://github.com/bacinger/f1-circuits" target="_blank" rel="noreferrer">T. Bacinger</a> · Madrid adapted from <a href="https://geoportal.madrid.es/IDEAM_WBGEOPORTAL/dataset.iam?id=SPA_28079_CIRCUITO_F1_MADRING" target="_blank" rel="noreferrer">Ayuntamiento de Madrid</a>, 3 July 2026.
        </p>
      </div>}
    </dialog>
  </>;
}
