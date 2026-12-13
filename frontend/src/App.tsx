import { useEffect, useState } from "react";
import { ReplayPlayer, type Replay } from "./ReplayPlayer";
import { Sandbox } from "./Sandbox";
import { formatSpeed } from "./speed";

type CatalogEntry = { id: string; name: string; file: string };

const replayRoot = `${import.meta.env.BASE_URL}replays/`;

async function loadJson<T>(file: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(replayRoot + file, { signal });
  if (!response.ok) throw new Error(`Replay request failed (HTTP ${response.status})`);
  return response.json() as Promise<T>;
}

function RecordedReplays() {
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
              {Object.entries(active?.runs ?? {}).map(([key, value]) => (
                <option key={key} value={key}>{value.label.replace(`${value.speedCapMps} m/s`, formatSpeed(value.speedCapMps))}</option>
              ))}
            </select>
          </label>
          {run && <div className="cap-label">Speed cap <strong>{formatSpeed(run.speedCapMps)}</strong></div>}
        </div>
        {active && run ? <ReplayPlayer key={`${active.trackId}:${runKey}`} replay={active} run={run} /> :
          <div className="load-state" role={error ? "alert" : "status"}>
            {error || "Loading recorded telemetry…"}
            {error && <button onClick={() => { setError(""); setAttempt((value) => value + 1); }}>Try again</button>}
          </div>}
        <footer className="page-footer">OptiLine simulation <span>Recorded vehicle commands</span></footer>
      </main>
  );
}

export function App() {
  const sandbox = new URLSearchParams(window.location.search).get("mode") === "sandbox";
  return (
    <>
      <header className="pit-bar">
        <div className="shell pit-bar-inner">
          <span className="wordmark"><img src={`${import.meta.env.BASE_URL}optiline-mark.png`} width={28} height={28} alt="" />OptiLine</span>
          <nav aria-label="OptiLine views">
            <a href={import.meta.env.BASE_URL} aria-current={sandbox ? undefined : "page"}>Replays</a>
            <a href={`${import.meta.env.BASE_URL}?mode=sandbox`} aria-current={sandbox ? "page" : undefined}>Live sandbox</a>
          </nav>
        </div>
      </header>
      {sandbox ? <Sandbox /> : <RecordedReplays />}
    </>
  );
}
