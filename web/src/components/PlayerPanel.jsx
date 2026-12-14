import React, { useState } from "react";
import {
  DEV_CARD_META,
  DEV_CARD_ORDER,
  HUMAN_ID,
  PLAYER_COLORS,
  PLAYER_NAMES,
  RESOURCE_META,
  RESOURCE_ORDER,
  victoryPointCards,
  visibleVp,
} from "../format.js";

const PLAY_TYPE = {
  KNIGHT: "PLAY_KNIGHT",
  MONOPOLY: "PLAY_MONOPOLY",
  YEAR_OF_PLENTY: "PLAY_YEAR_OF_PLENTY",
  ROAD_BUILDING: "PLAY_ROAD_BUILDING",
};
const multisetKey = (arr) => [...arr].sort().join(",");
const BOT_NAMES = { "tempered-blend": "NN-MCTS", heuristic: "Heuristic MCTS" };

function totalResources(resources) {
  return Object.values(resources).reduce((a, b) => a + b, 0);
}

function totalDev(player) {
  const sum = (obj) => Object.values(obj).reduce((a, b) => a + b, 0);
  return sum(player.dev_cards) + sum(player.new_dev_cards);
}

function ResourceToken({ resource, className = "resource-icon" }) {
  const meta = RESOURCE_META[resource];
  return (
    <span className={className} style={{ "--res": meta.color }} title={meta.label}>
      {meta.icon}
    </span>
  );
}

function CardStats({ player, resourceTotal, devTotal, cardTotal, discardRisk }) {
  return (
    <div className="stockpile">
      <span>{cardTotal} cards</span>
      <span className={discardRisk ? "warn" : ""}>{resourceTotal} res</span>
      <span>{devTotal} dev</span>
      <span>{5 - player.settlements_remaining}/5 settlements</span>
      <span>{4 - player.cities_remaining}/4 cities</span>
      <span>{15 - player.roads_remaining}/15 roads</span>
    </div>
  );
}

export default function PlayerPanel({
  state, playerId, targetVp, byType = {}, onAction, onToggleMode, actionMode,
  spectator = false, playerName = PLAYER_NAMES[playerId], bot,
}) {
  const player = state.players[playerId];
  const isHuman = playerId === HUMAN_ID;
  const isTurn = state.current_player === playerId && state.phase !== "GAME_OVER";
  const showHand = isHuman || spectator || player.total_vp != null;
  const resourceTotal = player.resource_count ?? totalResources(player.resources);
  const devTotal = player.dev_card_count ?? totalDev(player);
  const cardTotal = resourceTotal + devTotal;
  const discardRisk = resourceTotal > state.config.discard_limit;
  const vp = player.total_vp ?? (spectator
    ? visibleVp(state, playerId) + victoryPointCards(player)
    : (isHuman ? state.own_total_vp : player.visible_vp));

  const [picker, setPicker] = useState(null);
  const [yopPick, setYopPick] = useState([]);

  const playable = (c) => !spectator && !!PLAY_TYPE[c] && (byType[PLAY_TYPE[c]]?.length ?? 0) > 0;
  const cardActive = (c) =>
    (c === "KNIGHT" && actionMode === "KNIGHT") ||
    (c === "ROAD_BUILDING" && actionMode === "ROAD_BUILDING") ||
    (c === "MONOPOLY" && picker === "MONOPOLY") ||
    (c === "YEAR_OF_PLENTY" && picker === "YOP");

  const clickCard = (c) => {
    if (!playable(c)) return;
    if (c === "KNIGHT") {
      setPicker(null);
      onToggleMode("KNIGHT");
    } else if (c === "ROAD_BUILDING") {
      setPicker(null);
      onToggleMode("ROAD_BUILDING");
    } else if (c === "MONOPOLY") {
      if (actionMode) onToggleMode(null);
      setYopPick([]);
      setPicker((p) => (p === "MONOPOLY" ? null : "MONOPOLY"));
    } else if (c === "YEAR_OF_PLENTY") {
      if (actionMode) onToggleMode(null);
      setYopPick([]);
      setPicker((p) => (p === "YOP" ? null : "YOP"));
    }
  };

  const playMonopoly = (res) => {
    const action = (byType.PLAY_MONOPOLY ?? []).find((item) => item.payload.resource === res);
    if (action) {
      onAction(action);
      setPicker(null);
    }
  };
  const addYop = (res) => setYopPick((cur) => (cur.length >= 2 ? [res] : [...cur, res]));
  const yopAction =
    yopPick.length === 2
      ? (byType.PLAY_YEAR_OF_PLENTY ?? []).find((item) => multisetKey(item.payload.resources) === multisetKey(yopPick))
      : null;
  const takeYop = () => {
    if (yopAction) {
      onAction(yopAction);
      setPicker(null);
      setYopPick([]);
    }
  };

  const held = showHand
    ? DEV_CARD_ORDER.filter((card) => (player.dev_cards[card] || 0) + (player.new_dev_cards[card] || 0) > 0)
    : [];
  const played = DEV_CARD_ORDER.filter((card) => player.played_dev_cards?.[card] > 0);

  return (
    <div className={`panel player-panel ${isTurn ? "active-turn" : ""}`}>
      <div className="player-head">
        <span className="player-chip" style={{ background: PLAYER_COLORS[playerId] }} />
        <h2>{playerName}</h2>
        {isTurn && <span className="turn-tag">to move</span>}
        <span className="vp-badge">{vp}/{targetVp} VP</span>
      </div>

      {bot && (
        <p className="bot-model-note" role="status">
          <strong>{BOT_NAMES[bot.bot] ?? bot.bot}</strong>
          {" · "}{bot.deadline_s} s per move
          {bot.manifest_sha256 && <span title={bot.manifest_sha256}> · {bot.manifest_sha256.slice(0, 8)}</span>}
          {bot.default_provisional && (
            <span className="bot-default">{BOT_NAMES[bot.default_opponent] ?? bot.default_opponent} is the provisional default.</span>
          )}
          {bot.fallback && <span className="bot-fallback">NN-MCTS unavailable. Using the heuristic for this game.</span>}
        </p>
      )}

      <div className="badges">
        {state.longest_road_owner === playerId && <span className="badge">Longest Road</span>}
        {state.largest_army_owner === playerId && <span className="badge">Largest Army ({player.played_knights})</span>}
        {discardRisk && <span className="badge danger">Discard risk</span>}
      </div>

      <div className="resources">
        {RESOURCE_ORDER.map((res) => (
          <div className="resource" key={res} title={RESOURCE_META[res].label}>
            <ResourceToken resource={res} />
            <span className="resource-count">{player.resources[res] ?? 0}</span>
          </div>
        ))}
      </div>

      <CardStats player={player} resourceTotal={resourceTotal} devTotal={devTotal} cardTotal={cardTotal} discardRisk={discardRisk} />

      <div className="dev-hand">
        <span className="dev-hand-label">Dev cards</span>
        {!showHand ? (
          <div className="dev-hand-cards">
            <span className="dev-card" title="Held from earlier turns">{player.old_dev_card_count} old</span>
            <span className="dev-card" title="Bought this turn">{player.new_dev_card_count} new</span>
          </div>
        ) : held.length === 0 ? (
          <span className="dev-hand-empty">none</span>
        ) : (
          <div className="dev-hand-cards">
            {held.map((card) => {
              const count = (player.dev_cards[card] || 0) + (player.new_dev_cards[card] || 0);
              const canPlay = playable(card);
              const Tag = canPlay ? "button" : "span";
              return (
                <Tag
                  key={card}
                  className={`dev-card${canPlay ? " playable" : ""}${cardActive(card) ? " active" : ""}`}
                  title={canPlay ? `Play ${DEV_CARD_META[card].label}` : DEV_CARD_META[card].label}
                  onClick={canPlay ? () => clickCard(card) : undefined}
                >
                  <span className="dev-card-icon">{DEV_CARD_META[card].icon}</span>
                  <span className="dev-card-count">{count}</span>
                </Tag>
              );
            })}
          </div>
        )}
      </div>

      {player.played_dev_cards && (
        <div className="dev-hand">
          <span className="dev-hand-label">Played dev cards</span>
          {played.length === 0 ? (
            <span className="dev-hand-empty">none</span>
          ) : (
            <div className="dev-hand-cards">
              {played.map((card) => (
                <span className="dev-card" key={card}>
                  {DEV_CARD_META[card].label} ×{player.played_dev_cards[card]}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {picker === "MONOPOLY" && (byType.PLAY_MONOPOLY?.length ?? 0) > 0 && (
        <div className="inset">
          <p className="dev-hint">Monopoly - take all of one resource</p>
          <div className="res-chips">
            {RESOURCE_ORDER.map((resource) => (
              <button key={resource} className="res-chip" onClick={() => playMonopoly(resource)} title={RESOURCE_META[resource].label}>
                <ResourceToken resource={resource} className="res-chip-icon" />
              </button>
            ))}
          </div>
        </div>
      )}

      {picker === "YOP" && (byType.PLAY_YEAR_OF_PLENTY?.length ?? 0) > 0 && (
        <div className="inset">
          <p className="dev-hint">
            Year of Plenty - pick 2{" "}
            {yopPick.length > 0 && <strong>{yopPick.map((resource) => RESOURCE_META[resource].icon).join(" ")}</strong>}
          </p>
          <div className="res-chips">
            {RESOURCE_ORDER.map((resource) => (
              <button key={resource} className="res-chip" onClick={() => addYop(resource)} title={RESOURCE_META[resource].label}>
                <ResourceToken resource={resource} className="res-chip-icon" />
              </button>
            ))}
          </div>
          <div className="confirm-actions">
            <button className="btn-primary" disabled={!yopAction} onClick={takeYop}>Take</button>
            {yopPick.length > 0 && <button className="btn-secondary" onClick={() => setYopPick([])}>Clear</button>}
          </div>
        </div>
      )}
    </div>
  );
}
