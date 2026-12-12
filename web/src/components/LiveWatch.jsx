import React, { useEffect, useRef, useState } from "react";
import { botStep, listAgents, newWatch } from "../api.js";
import { actionLabel, PLAYER_COLORS, RESOURCE_META } from "../format.js";
import ActionLog from "./ActionLog.jsx";
import Board from "./Board.jsx";
import DecisionPanel from "./DecisionPanel.jsx";
import { PlaybackControls, PLY_MS, seatNames, SpectatorHands } from "./Spectator.jsx";
import "./LiveWatch.css";

// Matches the server's watch limits (routes_games._MAX_WATCH_CONFIG).
const OPTION_MAX = { it: 2000, d: 50, b: 64 };
const OPTIONS = {
  it: "Iterations", d: "Rollout depth", b: "Branch limit", discard: "Discard strategy",
  roads: "Road scoring", chance: "Chance nodes", widen: "Progressive widening",
};

function AgentPicker({ agents, seat, value, onChange }) {
  const { name, options } = value;
  const agent = agents.find((item) => item.name === name);
  return (
    <fieldset>
      <legend><span className="player-chip" style={{ background: PLAYER_COLORS[seat] }} />Seat {seat}</legend>
      <select aria-label={`Seat ${seat} agent`} value={name}
        onChange={(event) => onChange({ name: event.target.value, options: {} })}>
        {agents.map(({ name }) => <option key={name} value={name}>{name}</option>)}
      </select>
      {name === "legacy" && <p>Frozen legacy sees the private game state and reports no search detail.</p>}
      {name === "optimal" && <p>Alias for mcts.</p>}
      {Object.entries(agent.options).map(([key, type]) => {
        const input = {
          value: options[key] ?? "",
          onChange: (event) => onChange({ name, options: { ...options, [key]: event.target.value } }),
        };
        return (
          <label key={key}>
            {OPTIONS[key] ?? key}
            {type === "flag" ? (
              <select {...input}>
                <option value="">Default</option>
                <option value="1">On</option>
                <option value="0">Off</option>
              </select>
            ) : <input type="number" min="1" max={OPTION_MAX[key]} step="1" placeholder="Default" {...input} />}
          </label>
        );
      })}
    </fieldset>
  );
}

function spec({ name, options }) {
  const values = Object.entries(options).filter(([, value]) => value).map(([key, value]) => `${key}=${value}`);
  return values.length ? `${name}:${values.join(",")}` : name;
}

function moveEntry({ action, observation }, names) {
  const player = action.player_id;
  let label = actionLabel(action, names);
  if (action.action_type === "ROLL_DICE") label = `Rolled ${observation.dice_roll}`;
  const stolen = action.chance?.resource;
  if (stolen) label += ` (${RESOURCE_META[stolen]?.label ?? stolen} stolen)`;
  return { player, text: `${names[player]} · ${label}`, kind: stolen ? "steal" : "action" };
}

function Match({ initial }) {
  const [position, setPosition] = useState(initial);
  const [entries, setEntries] = useState([]);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [preview, setPreview] = useState(null);
  const inFlight = useRef(false);
  const { observation, hands, winner, ply, action } = position;
  const state = {
    ...observation,
    players: observation.public_players.map((player) => ({ ...player, ...hands[player.player_id] })),
  };
  const names = seatNames(initial.agents.map((agent) => agent.spec.split(":")[0]));
  const done = winner != null;
  const payout = action?.action_type === "ROLL_DICE" ? { number: observation.dice_roll, fxId: ply } : null;

  // A step commits on the server. Pausing lets that request finish, then schedules no more.
  async function advance() {
    if (done || inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    setError(null);
    try {
      const next = await botStep(position);
      if (next.action) setEntries((log) => [...log, moveEntry(next, names)]);
      setPreview(null);
      setPosition(next);
      if (next.winner != null) setPlaying(false);
    } catch (err) {
      setError(err.message);
      setPlaying(false);
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  }

  useEffect(() => {
    if (!playing || busy || done) return;
    const timer = setTimeout(advance, speed ? PLY_MS / speed : 0);
    return () => clearTimeout(timer);
  }, [playing, busy, done, position, speed]);

  return (
    <div className="replay-layout watch-layout">
      <section className="replay-stage" aria-label="Live match">
        <div className="panel replay-controls">
          <div className="replay-position">
            <strong role="status">
              {done ? `${names[winner]} won` : `${names[state.chooser]} ${busy ? "is thinking…" : "to move"}`}
            </strong>
            <span>Turn {state.turn_number} · Ply {ply}</span>
          </div>
          <PlaybackControls
            live playing={playing} togglePlayback={() => setPlaying(!playing)} playDisabled={done}
            next={busy || playing || done ? null : advance} speed={speed} setSpeed={setSpeed}
          />
          {error && <p role="alert">{error}</p>}
        </div>
        <Board state={state} payout={payout} previewAction={preview ?? action} />
        <details className="watch-identities" open={ply === 0}>
          <summary>Pinned agents · {initial.deadline_s == null ? "Fixed budget" : `${initial.deadline_s} s per move`}</summary>
          {initial.agents.map((agent, seat) => (
            <p key={seat}>
              <strong>Seat {seat}</strong> {agent.spec}
              <small>Registry v{agent.registry_version} · {agent.model_digest ?? "No model"}</small>
            </p>
          ))}
        </details>
      </section>
      <SpectatorHands state={state} names={names} />
      <aside className="watch-notes" aria-label="Match details">
        <DecisionPanel key={ply} position={position} names={names} onPreview={setPreview} />
        <ActionLog entries={entries} emptyMessage="No moves yet." />
      </aside>
    </div>
  );
}

export default function LiveWatch({ onBack }) {
  const [agents, setAgents] = useState(null);
  const [seats, setSeats] = useState([{ name: "mcts", options: {} }, { name: "greedy", options: {} }]);
  const [timed, setTimed] = useState(false);
  const [seconds, setSeconds] = useState("1.5");
  const [match, setMatch] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    listAgents(controller.signal).then((catalog) => {
      if (catalog.watch_version !== 1) throw new Error("Unsupported watch version. Update the local API and web app.");
      setAgents(catalog.agents);
    }).catch((err) => {
      if (!controller.signal.aborted) setError(err.message);
    });
    return () => controller.abort();
  }, []);

  async function start(event) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      setMatch(await newWatch(seats.map(spec), timed ? Number(seconds) : null));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="replay-viewer live-watch">
      <header className="replay-header">
        <button className="btn-secondary" onClick={onBack}>Back to game</button>
        <h1>Watch live</h1>
        {match && <button className="btn-secondary" onClick={() => setMatch(null)}>New match</button>}
      </header>
      {match ? <Match initial={match} /> : (
        <form className="panel watch-setup" onSubmit={start}>
          {!agents && !error && <p role="status">Loading agents…</p>}
          {agents && (
            <>
              <div className="watch-seats">
                {seats.map((seat, index) => (
                  <AgentPicker key={index} agents={agents} seat={index} value={seat}
                    onChange={(value) => setSeats(seats.map((item, i) => i === index ? value : item))} />
                ))}
              </div>
              <div className="watch-budget">
                <label>
                  <input type="checkbox" checked={timed} onChange={(event) => setTimed(event.target.checked)} />
                  Limit time per move
                </label>
                {timed ? (
                  <label>
                    <input required type="number" min="0" max="60" step="any" value={seconds}
                      onChange={(event) => setSeconds(event.target.value)} />
                    seconds
                  </label>
                ) : <span>Fixed budget</span>}
                <button className="btn-primary" disabled={busy}>{busy ? "Starting…" : "Start match"}</button>
              </div>
            </>
          )}
          {error && <p role="alert">{error}</p>}
        </form>
      )}
    </main>
  );
}
