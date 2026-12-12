import React from "react";
import BankPanel from "./BankPanel.jsx";
import PlayerPanel from "./PlayerPanel.jsx";

export const PLY_MS = 800;

export function seatNames(agents) {
  const names = [0, 1].map((seat) => {
    const agent = agents?.[seat];
    return (typeof agent === "string" ? agent : agent?.name ?? agent?.spec) || `Seat ${seat}`;
  });
  return names[0] === names[1] ? names.map((name, seat) => `${name} (seat ${seat})`) : names;
}

export function SpectatorHands({ state, names }) {
  return (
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
  );
}

export function PlaybackControls({
  playing, togglePlayback, playDisabled, restart, previous, next, speed, setSpeed, live = false,
}) {
  return (
    <div className="replay-transport">
      {!live && (
        <button className="btn-secondary" disabled={!previous} onClick={previous}>Previous</button>
      )}
      <button className="btn-primary" disabled={playDisabled} onClick={togglePlayback}>
        {playing ? "Pause" : restart ? "Replay" : "Play"}
      </button>
      <button className="btn-secondary" disabled={!next} onClick={next}>
        {live ? "Step" : "Next"}
      </button>
      <label className="replay-speed">
        Speed
        <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
          {[0.5, 1, 2, 4].map((rate) => <option key={rate} value={rate}>{rate}×</option>)}
          {live && <option value={0}>Max</option>}
        </select>
      </label>
    </div>
  );
}
