// Thin client for the Catan FastAPI backend. In dev, calls go through the Vite
// proxy at /api -> http://127.0.0.1:8000.
const BASE = import.meta.env.VITE_API_BASE ?? "/api";

// Set by App.jsx from the Supabase session (see ../supabase.js). Attached to
// every request when present so the backend can tie a finished game to the
// signed-in user; null (the default, and always the case if Supabase isn't
// configured) means requests go out exactly as before - fully anonymous.
let authToken = null;
export function setAuthToken(token) {
  authToken = token ?? null;
}

function authHeaders() {
  return authToken ? { Authorization: `Bearer ${authToken}` } : {};
}

async function post(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(body ?? {}),
  });
  if (!res.ok) {
    const error = await res.json().catch(() => null);
    const message = typeof error?.detail === "string" ? error.detail : `${path} failed (${res.status})`;
    throw new Error(message);
  }
  return res.json();
}

async function get(path, signal) {
  const res = await fetch(`${BASE}${path}`, { headers: authHeaders(), signal });
  if (!res.ok) {
    const text = await res.text();
    throw Object.assign(new Error(`${path} failed (${res.status}): ${text}`), { status: res.status });
  }
  return res.json();
}

export const newGame = (opponent, difficulty) => post("/games/new", { opponent, difficulty });
export const listAgents = (signal) => get("/games/agents", signal);
export const newWatch = (agents, deadline_s) => post("/games/new", { spectator: true, agents, deadline_s });
export const applyAction = ({ game_id, ply }, action) => post("/games/action", { game_id, ply, action });
export const botStep = ({ game_id, ply }) => post("/games/bot-step", { game_id, ply });
export const listReplays = (signal) => get("/replays", signal);
export const getReplay = (id, signal) => get(`/replays/${encodeURIComponent(id)}`, signal);
export const getReplayStates = (id, from, to, signal) =>
  get(`/replays/${encodeURIComponent(id)}/states?from=${from}&to=${to}`, signal);

// Recent completed games for the signed-in user (requires an auth token, see
// setAuthToken above); returns { games: [] } if signed out or unconfigured.
export const myGameHistory = (limit = 20) => get(`/games/history/me?limit=${limit}`);
