import React from "react";
import { RESOURCE_META, RESOURCE_ORDER } from "../format.js";

// Bank stock comes from the engine (state.bank_counts), never from client arithmetic.
export default function BankPanel({ state }) {
  const bank = state.bank_counts;
  const devLeft = state.dev_cards_remaining ?? state.dev_card_deck?.length ?? 0;

  return (
    <div className="panel bank-panel">
      <h2>Bank</h2>
      <div className="bank-res">
        {RESOURCE_ORDER.map((resource) => {
          const count = bank?.[resource];
          return (
            <div className="bank-cell" key={resource} title={RESOURCE_META[resource].label}>
              <span className="bank-icon" style={{ "--res": RESOURCE_META[resource].color }}>
                {RESOURCE_META[resource].icon}
              </span>
              <span className="bank-count">{count == null ? "–" : Math.max(0, count)}</span>
            </div>
          );
        })}
      </div>
      <div className="bank-dev">
        <span>Dev card deck</span>
        <strong>{devLeft}</strong>
      </div>
    </div>
  );
}
