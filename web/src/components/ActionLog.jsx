import React, { useEffect, useRef } from "react";
import { PLAYER_COLORS } from "../format.js";

export default function ActionLog({ entries, emptyMessage = "No actions yet. Place your first settlement to begin." }) {
  const listRef = useRef(null);
  useEffect(() => {
    const list = listRef.current;
    if (list) list.scrollTop = list.scrollHeight;
  }, [entries.length]);

  return (
    <div className="panel log-panel">
      <h2>Action Log</h2>
      <div className="log-list" ref={listRef}>
        {entries.length === 0 && <p className="muted">{emptyMessage}</p>}
        {entries.map((entry, i) => (
          <div className={`log-entry ${entry.kind ?? "action"}`} key={i}>
            <span className="log-dot" style={{ background: PLAYER_COLORS[entry.player] ?? "#888" }} />
            <span className="log-text">{entry.text}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
