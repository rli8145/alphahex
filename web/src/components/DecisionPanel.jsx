import React from "react";
import { actionLabel, PLAYER_COLORS } from "../format.js";

const REASONS = {
  shortcut: "Shortcut · The agent chose without running a tree search.",
  unavailable: "Unavailable · The agent reported no search detail.",
  not_search: "Non-search agent · This agent does not run a tree search.",
};

function Candidates({ analysis, names, onPreview }) {
  const rows = [...analysis.candidates].sort((a, b) => b.visits - a.visits);
  return (
    <div className="watch-candidates">
      <table>
        <thead>
          <tr><th>Candidate</th><th>Visits</th><th>Prior</th><th>Search estimate (uncalibrated)</th></tr>
        </thead>
        <tbody>
          {rows.map(({ action, visits, prior, search_estimate }, index) => {
            const label = actionLabel(action, names);
            const chosen = label === actionLabel(analysis.action, names);
            return (
              <tr key={index} className={chosen ? "chosen" : undefined} tabIndex={0}
                onMouseEnter={() => onPreview(action)} onMouseLeave={() => onPreview(null)}
                onFocus={() => onPreview(action)} onBlur={() => onPreview(null)}>
                <td>{chosen && "✓ "}{label}</td>
                <td>{visits}</td>
                <td>{prior.toFixed(3)}</td>
                <td>{search_estimate?.toFixed(3) ?? "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export default function DecisionPanel({ position, names, onPreview }) {
  const { action, analysis, deadline_fallback } = position;
  const chosen = analysis?.action ?? action;
  return (
    <section className="panel watch-analysis">
      <h2>Last decision</h2>
      {!chosen ? <p>Play or step to see the first decision.</p> : (
        <strong style={{ color: PLAYER_COLORS[chosen.player_id] }}>
          {names[chosen.player_id]} · {actionLabel(chosen, names)}
        </strong>
      )}
      {deadline_fallback && <p>Deadline missed. The server played the first legal move.</p>}
      {chosen && !analysis && <p>Analysis unavailable for this move.</p>}
      {analysis && (
        <>
          <dl>
            <div><dt>Elapsed</dt><dd>{(analysis.elapsed_s * 1000).toFixed(1)} ms</dd></div>
            {analysis.iterations != null && <div><dt>Iterations</dt><dd>{analysis.iterations}</dd></div>}
            {analysis.root_coverage != null && (
              <div><dt>Root coverage</dt><dd>{(100 * analysis.root_coverage).toFixed(1)}%</dd></div>
            )}
            {analysis.max_depth != null && <div><dt>Max depth</dt><dd>{analysis.max_depth}</dd></div>}
            {analysis.mean_depth != null && <div><dt>Mean depth</dt><dd>{analysis.mean_depth.toFixed(2)}</dd></div>}
            {analysis.mode && <div><dt>Budget</dt><dd>{analysis.mode === "fixed" ? "Fixed" : "Timed"}</dd></div>}
          </dl>
          {analysis.stopped_by_deadline && <p>Search stopped at the time limit.</p>}
          {analysis.searched ? (
            <Candidates analysis={analysis} names={names} onPreview={onPreview} />
          ) : !deadline_fallback && <p>{REASONS[analysis.search_detail]}</p>}
        </>
      )}
    </section>
  );
}
