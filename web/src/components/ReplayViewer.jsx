import React, { useEffect, useMemo, useState } from "react";
import { getReplay, getReplayStates, listReplays } from "../api.js";
import { actionLabel, DEV_CARD_META, RESOURCE_META } from "../format.js";
import ActionLog from "./ActionLog.jsx";
import BankPanel from "./BankPanel.jsx";
import Board from "./Board.jsx";
import PlayerPanel from "./PlayerPanel.jsx";

const FRAME_BATCH = 16;
const PLY_MS = 800;
const STOP_LABELS = {
  finished: "Finished",
  turn_cap: "Turn limit reached",
  action_cap: "Action limit reached",
  error: "Recording stopped with an error",
};

function seatNames(agents) {
  const names = [0, 1].map((seat) => {
    const agent = agents?.[seat];
    return (typeof agent === "string" ? agent : agent?.name ?? agent?.spec) || `Seat ${seat}`;
  });
  return names[0] === names[1] ? names.map((name, seat) => `${name} (seat ${seat})`) : names;
}

function resultLabel(result, names) {
  if (names[result.winner]) return `${names[result.winner]} won`;
  return STOP_LABELS[result.stop_reason] ?? "No result recorded";
}

function eventLine(event, names) {
  const roll = event.outcomes.find((outcome) => outcome.kind === "roll");
  const draw = event.outcomes.find((outcome) => outcome.kind === "draw");
  const steal = event.outcomes.find((outcome) => outcome.kind === "steal");
  let text = actionLabel(event.action, names);
  if (roll) text = `Rolled ${roll.total}`;
  if (draw) text = `Drew ${DEV_CARD_META[draw.card]?.label ?? draw.card}`;
  if (steal?.resource) text += ` (${RESOURCE_META[steal.resource]?.label ?? steal.resource} stolen)`;
  return { player: event.actor, text: `${names[event.actor]} · ${text}`, kind: steal?.resource ? "steal" : "action" };
}

function batchSlot(from) {
  return (from / FRAME_BATCH) % 2;
}

function plyInBatch(ply, { from, to }) {
  return Math.max(from, Math.min(ply, to));
}

function closestFrames(batches, ply) {
  let closest;
  let distance = Infinity;
  for (const batch of Object.values(batches)) {
    const frames = batch?.frames;
    if (!frames) continue;
    const offset = Math.abs(ply - plyInBatch(ply, frames));
    if (offset < distance) {
      closest = frames;
      distance = offset;
    }
  }
  return closest;
}

function FrameBatchRequest({ replayId, from, to, setBatches }) {
  useEffect(() => {
    const controller = new AbortController();
    function finish(result) {
      if (!controller.signal.aborted) {
        setBatches((batches) => ({ ...batches, [batchSlot(from)]: { from, ...result } }));
      }
    }
    getReplayStates(replayId, from, to, controller.signal).then(
      (frames) => finish({ frames }),
      (error) => finish({ error: error.message }),
    );
    return () => controller.abort();
  }, [replayId, from, to, setBatches]);
  return null;
}

function ReplayPlayback({ replayId }) {
  const [archive, setArchive] = useState(null);
  const [archiveError, setArchiveError] = useState(null);
  const [batches, setBatches] = useState({});
  const [ply, setPly] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);

  useEffect(() => {
    const controller = new AbortController();
    getReplay(replayId, controller.signal)
      .then((file) => {
        if (file.kind === "archive") setArchive(file);
        else setArchiveError("This replay contains only a summary.");
      })
      .catch((error) => {
        if (!controller.signal.aborted) setArchiveError(error.message);
      });
    return () => controller.abort();
  }, [replayId]);

  const lastPly = archive?.events.length ?? 0;
  const firstInBatch = Math.floor(ply / FRAME_BATCH) * FRAME_BATCH;
  const slot = batchSlot(firstInBatch);
  const currentBatch = batches[slot]?.from === firstInBatch ? batches[slot] : null;
  const frames = currentBatch?.frames ?? closestFrames(batches, ply);
  const currentFrameError = currentBatch?.error;
  const loadingFrame = !currentBatch?.frames && !currentFrameError;
  const nextBatch = firstInBatch + FRAME_BATCH;
  const batchStarts = currentBatch?.frames && nextBatch <= lastPly ? [firstInBatch, nextBatch] : [firstInBatch];

  // Every frame, including ply 0, comes from the states endpoint so it carries bank_counts.
  const framePly = frames ? plyInBatch(ply, frames) : 0;
  const state = frames ? frames.states[framePly - frames.from] : null;

  useEffect(() => {
    if (currentFrameError) setPlaying(false);
  }, [currentFrameError]);

  useEffect(() => {
    if (!playing || loadingFrame || currentFrameError || ply >= lastPly) return;
    const timer = setTimeout(() => {
      setPly(ply + 1);
      if (ply + 1 === lastPly) setPlaying(false);
    }, PLY_MS / speed);
    return () => clearTimeout(timer);
  }, [playing, loadingFrame, currentFrameError, ply, lastPly, speed]);

  const names = useMemo(() => seatNames(archive?.header.agents), [archive]);
  const entries = useMemo(() => archive?.events.map((event) => eventLine(event, names)) ?? [], [archive, names]);

  if (archiveError) return <p className="panel" role="alert">{archiveError}</p>;
  if (!archive) return <p className="panel" role="status">Loading replay…</p>;

  const event = archive.events[framePly - 1];
  const roll = event?.outcomes.find((outcome) => outcome.kind === "roll");
  const payout = roll ? { number: roll.total, fxId: framePly } : null;

  function seek(next) {
    const from = Math.floor(next / FRAME_BATCH) * FRAME_BATCH;
    if (from !== firstInBatch) retryBatch(from);
    setPlaying(false);
    setPly(next);
  }

  function retryBatch(from) {
    const index = batchSlot(from);
    setBatches((previous) => {
      const batch = previous[index];
      return batch?.from === from && batch.error ? { ...previous, [index]: null } : previous;
    });
  }

  function togglePlayback() {
    if (!playing && ply === lastPly) {
      retryBatch(0);
      setPly(0);
    }
    setPlaying(!playing);
  }

  return (
    <div className="replay-layout">
      {/* A prefetch keeps its key when playback enters that batch. */}
      {batchStarts.filter((from) => batches[batchSlot(from)]?.from !== from).map((from) => (
        <FrameBatchRequest
          key={from}
          replayId={replayId}
          from={from}
          to={Math.min(lastPly, from + FRAME_BATCH - 1)}
          setBatches={setBatches}
        />
      ))}
      <section className="replay-stage" aria-label="Replay playback">
        <div className="panel replay-controls">
          <div className="replay-position">
            <strong>{entries[framePly - 1]?.text ?? "Starting position"}</strong>
            <label htmlFor="replay-ply">Ply {ply} / {lastPly}</label>
          </div>
          <input
            id="replay-ply"
            type="range"
            min={0}
            max={lastPly}
            value={ply}
            disabled={lastPly === 0}
            onChange={(event) => seek(Number(event.target.value))}
          />
          <div className="replay-transport">
            <button className="btn-secondary" disabled={ply === 0} onClick={() => seek(ply - 1)}>
              Previous
            </button>
            <button className="btn-primary" disabled={lastPly === 0 || !!currentFrameError} onClick={togglePlayback}>
              {playing ? "Pause" : ply === lastPly && lastPly !== 0 ? "Replay" : "Play"}
            </button>
            <button className="btn-secondary" disabled={ply === lastPly} onClick={() => seek(ply + 1)}>
              Next
            </button>
            <label className="replay-speed">
              Speed
              <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
                {[0.5, 1, 2, 4].map((rate) => <option key={rate} value={rate}>{rate}×</option>)}
              </select>
            </label>
          </div>
          {loadingFrame && <p role="status">Loading ply {ply}…</p>}
          {currentFrameError && (
            <>
              <p role="alert">{currentFrameError}</p>
              <button
                className="btn-secondary"
                onClick={() => retryBatch(firstInBatch)}
              >
                Retry loading frame
              </button>
            </>
          )}
          {state && framePly === lastPly && <p>{resultLabel(archive.result, names)}</p>}
        </div>
        {state && <Board state={state} payout={payout} />}
      </section>
      {state && (
        <>
          <aside className="replay-players" aria-label="Spectator hands">
            {names.map((name, seat) => (
              <PlayerPanel
                key={seat}
                state={state}
                playerId={seat}
                targetVp={state.config.target_vp}
                playerName={name}
                spectator
              />
            ))}
            <BankPanel state={state} />
          </aside>
          <ActionLog entries={entries.slice(0, framePly)} emptyMessage="No actions yet." />
        </>
      )}
    </div>
  );
}

export default function ReplayViewer({ onBack }) {
  const [listing, setListing] = useState(null);
  const [listingError, setListingError] = useState(null);
  const [refresh, setRefresh] = useState(0);
  const [selected, setSelected] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    listReplays(controller.signal).then(({ replays }) => setListing(replays)).catch((error) => {
      if (!controller.signal.aborted) setListingError(error);
    });
    return () => controller.abort();
  }, [refresh]);

  function refreshList() {
    setListing(null);
    setListingError(null);
    setRefresh((count) => count + 1);
  }

  return (
    <main className="replay-viewer">
      <header className="replay-header">
        <button className="btn-secondary" onClick={selected ? () => setSelected(null) : onBack}>
          {selected ? "Back to replays" : "Back to game"}
        </button>
        <h1>{selected ? seatNames(selected.agents).join(" vs ") : "Watch replays"}</h1>
        {!selected && <button className="btn-secondary" onClick={refreshList}>Refresh</button>}
      </header>
      {selected ? (
        <ReplayPlayback key={selected.id} replayId={selected.id} />
      ) : (
        <section className="panel replay-library" aria-label="Recorded games">
          {listingError?.status === 404 ? (
            <p role="alert">To watch replays, start the local API with <code>CATAN_LOCAL_REPLAYS=1</code>.</p>
          ) : listingError && <p role="alert">{listingError.message}</p>}
          {!listing && !listingError && <p role="status">Loading replays…</p>}
          {listing?.length === 0 && <p>No recordings in <code>data/replays/</code> yet.</p>}
          {!!listing?.length && (
            <ul>
              {listing.map((item) => {
                const names = seatNames(item.agents);
                return (
                  <li key={item.id}>
                    <div>
                      <strong>{names.join(" vs ")}</strong>
                      <small>{item.id}</small>
                    </div>
                    <span>
                      {resultLabel(item, names)}
                      {item.plies != null && ` · ${item.plies} plies`}
                    </span>
                    {item.playable ? (
                      <button className="btn-secondary" onClick={() => setSelected(item)} aria-label={`Watch ${item.id}`}>
                        Watch
                      </button>
                    ) : <span className="replay-legacy">Summary only</span>}
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      )}
    </main>
  );
}
