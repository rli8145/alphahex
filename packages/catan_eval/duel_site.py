"""Play a duel network on the VINCO site or against a local host (P6.4).

Each site view becomes a position in the fast engine: cards before the roll,
the balanced-dice state and one-card discards are all represented, unlike in
the older client path. VINCO's hidden hand comes from `vinco.Tracker`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from catan_eval import vinco
from catan_ml import duel

# Site resource order (brick, wood, sheep, wheat, ore) to the engine's (lumber, brick, wool, grain, ore).
TO_ENGINE = (1, 0, 2, 3, 4)
LEAST_SEARCH_S = 1.5
PHASE = dict(setup_settlement=0, setup_road=1, pre_roll=2, main=3, discard=4, robber=5, free_road=6)


def engine_order(site_counts):
    out = [0] * 5
    for i, n in enumerate(site_counts):
        out[TO_ENGINE[i]] = int(n)
    return out


class History:
    """Rolls in order, which the view does not carry."""

    def __init__(self):
        self.rolls, self.revision = [], 0

    def absorb(self, events):
        for e in sorted((e for e in events if e.get("revision", 0) > self.revision), key=lambda e: e["revision"]):
            if e["revision"] == self.revision:
                continue
            self.revision = e["revision"]
            if e["kind"] == "roll":
                self.rolls.append((e["seat"], int(re.search(r"(\d+)", e["text"]).group(1))))


def position(view, tracker, topo, history, rng) -> np.ndarray:
    """One engine position equal to the view from our seat."""
    games = duel.new_games([rng.getrandbits(48)])
    g, b, me = games[0], view["board"], tracker.human
    them = 1 - me
    for i, r in enumerate(b["resources"]):
        g["tres"][topo.hexes[i]] = -1 if r is None else TO_ENGINE[r]
        g["tnum"][topo.hexes[i]] = 0 if r is None else b["numbers"][i]
    g["port"][:] = 0
    for port in b["ports"]:
        for n in port["nodes"]:
            g["port"][topo.nodes[n]] = 6 if port["resource"] is None else TO_ENGINE[port["resource"]] + 1
    g["robber"] = topo.hexes[b["robber"]]
    for n, owner in enumerate(b["buildings"]):
        g["owner"][topo.nodes[n]], g["level"][topo.nodes[n]] = owner, b["levels"][n] if owner >= 0 else 0
    for e, owner in enumerate(b["roads"]):
        g["road"][topo.edges[e]] = owner
    g["res"][me] = engine_order(view["players"][me]["resource_hand"])
    g["res"][them] = engine_order(tracker.belief.best(rng))
    g["held"][me], g["fresh"][me] = view["dev_old"], view["dev_new"]
    for s in (0, 1):
        p = view["players"][s]
        towns = int(((g["owner"] == s) & (g["level"] == 1)).sum())
        cities = int(((g["owner"] == s) & (g["level"] == 2)).sum())
        g["settle_left"][s], g["city_left"][s] = 5 - towns, 4 - cities
        g["road_left"][s] = 15 - int((g["road"] == s).sum())
        g["played"][s] = [p["knights"], 0, *(tracker.played[s][k] for k in
                                            ("play_road_building", "play_year_of_plenty", "play_monopoly"))]
        if p["longest_road"]:
            g["lr"] = s
        if p["largest_army"]:
            g["la"] = s
    unseen = np.array([14, 5, 2, 2, 2]) - g["held"][me] - g["fresh"][me] - g["played"].sum(0)
    if (unseen < 0).any():
        raise vinco.BridgeError("more development cards seen than exist")
    held = view["players"][them]["dev_cards"]
    # A consistent sample. The network only sees their number; prefer other cards to hidden points.
    pool = [d for d in (0, 2, 3, 4, 1) for _ in range(unseen[d])]
    g["held"][them] = np.bincount(pool[:held], minlength=5)
    g["deck"] = unseen - g["held"][them]
    first = tracker.starting_player if tracker.starting_player is not None else me
    placed = int((g["owner"] >= 0).sum())
    phase = PHASE[view["phase"]]
    g["phase"], g["cur"], g["first"], g["turn"] = phase, me, first, tracker.turn
    g["turn_seat"] = me if tracker.turn_owner is None or phase < 2 else tracker.turn_owner
    g["step"] = 2 * placed if phase == 0 else 2 * placed - 1 if phase == 1 else 8
    if phase == 1:
        g["setup_node"] = topo.nodes[tracker.last_settlement[me]]
    g["free_roads"] = tracker.free_roads if phase == 6 else 0
    g["dev_used"], g["rolled"] = tracker.played_this_turn[g["turn_seat"]], phase not in (0, 1, 2)
    if phase in (5, 6):      # a Knight or Road Building may come before the roll
        g["rolled"] = bool(history.rolls) and tracker.rolls >= tracker.turn
    g["last_roll"] = view["last_roll"] or 0
    if phase == 4:
        g["owe"][me] = view["discard_required"]
    for seat, total in history.rolls:
        duel.library().duel_note_roll(duel._p(games), seat, total)
    duel.library().duel_refresh(duel._p(games))
    return games


def site_move(a, topo):
    """An engine action as the site's move."""
    back = {ours: site for site, ours in enumerate(TO_ENGINE)}
    if a < duel.CITY:
        return "build_settlement", [topo.nodes.index(a)]
    if a < duel.ROAD:
        return "build_city", [topo.nodes.index(a - duel.CITY)]
    if a < duel.ROBBER:
        return "build_road", [topo.edges.index(a - duel.ROAD)]
    if a < duel.ROLL:
        return "move_robber", [topo.hexes.index(a - duel.ROBBER)]
    if a < duel.PLENTY:
        return {duel.ROLL: "roll", duel.END: "end_turn", duel.BUY: "buy_dev", duel.KNIGHT: "play_knight",
                duel.ROADS: "play_road_building"}[a], []
    if a < duel.MONOPOLY:
        return "play_year_of_plenty", sorted(back[r] for r in duel.PAIRS[a - duel.PLENTY])
    if a < duel.TRADE:
        return "play_monopoly", [back[a - duel.MONOPOLY]]
    if a < duel.DISCARD:
        give, i = divmod(a - duel.TRADE, 4)
        return "bank_trade", [back[give], back[i + (i >= give)]]
    raise ValueError("discards are sent together")


class NetPlayer:
    """The network's top move, or the search's when given a config. `decide` returns an engine action."""

    def __init__(self, path, device="cpu", search=None, seed=0, player=None, judge=None):
        import torch

        from catan_ml import duel_net

        self.torch, self.device, self.path = torch, device, str(path)
        self.net, self.data = duel_net.load(path, device)
        self.buf, self.search, self.searcher, self.last = duel.Buffers(1), search, None, {}
        if search is not None:
            from catan_ml import duel_search

            self.helpers = {k: str(p) for k, p in (("player", player), ("judge", judge)) if p}
            nets = {k: duel_net.load(p, device)[0] for k, p in self.helpers.items()}
            self.searcher = duel_search.Searcher(self.net, search, device, **nets)
            self.rng = np.random.default_rng(seed)

    def describe(self):
        return dict(name="duel-net", path=self.path, provenance=self.data.get("provenance"),
                    update=self.data.get("update"), engine=duel.DUEL_VERSION,
                    search=None if self.search is None else dict(asdict(self.search), **self.helpers))

    def release(self):
        """Give cached GPU memory back, since a local opponent shares the card."""
        if self.device != "cpu":
            self.torch.cuda.empty_cache()

    def decide(self, games, parts=1):
        """`parts` is how many decisions one site move takes; they share the time limit.

        One search takes about a second even when it stops at the first check,
        so the network alone picks the cards of a discard too large for that.
        """
        torch, self.last = self.torch, {}
        if self.searcher is not None and self.search.seconds >= LEAST_SEARCH_S * parts:
            self.searcher.config = replace(self.search, seconds=self.search.seconds / parts)
            a, win, self.last = self.searcher.choose(games, self.rng)
            return a, win
        with torch.no_grad():
            x = [torch.as_tensor(a, device=self.device) for a in self.buf.encode(games)]
            logits, win, _ = self.net(*x)
            mask = torch.as_tensor(duel.legal(games), device=self.device).bool()
            return int(logits[0].masked_fill(~mask[0], -1e9).argmax()), float(torch.sigmoid(win[0]))


def legal_difference(games, view, topo):
    if view["phase"] == "discard":
        return {}
    ours = {(k, tuple(v)) for k, v in (site_move(int(a), topo) for a in np.flatnonzero(duel.legal(games)[0]))}
    theirs = {(a["kind"], tuple(sorted(a["args"]) if a["kind"] == "play_year_of_plenty" else a["args"]))
              for a in view["actions"]}
    return {} if ours == theirs else dict(ours=sorted(map(str, ours - theirs))[:9], site=sorted(map(str, theirs - ours))[:9])


def play(client, player, record: Path, seed: int, poll_s=1.0) -> dict:
    out = record.open("a", encoding="utf-8")

    def note(**row):
        out.write(json.dumps(row, default=str) + "\n")
        out.flush()

    client.session()
    match = client.create()
    view, game_id = match["view"], match["id"]
    if view["rules"] != vinco.RULES:
        raise vinco.BridgeError(f"site rules changed: {view['rules']}")
    topo, tracker = vinco.Topology.from_board(view["board"]), vinco.Tracker(human=view["human"])
    history, rng, stats = History(), random.Random(seed), Counter()
    note(kind="start", game_id=game_id, human=view["human"], board=view["board"], player=player.describe(), seed=seed)
    while True:
        events = match.get("events", []) + view.get("log", [])
        history.absorb({e["revision"]: e for e in events if "revision" in e}.values())
        tracker.absorb(view, events)
        if match.get("status") != "active" or view.get("winner") is not None:
            break
        if not vinco.our_turn(view):
            time.sleep(poll_s)
            match = client.get(game_id)
            view = match["view"]
            continue
        tracker.observe_bank(view)
        games = position(view, tracker, topo, history, rng)
        difference = legal_difference(games, view, topo)
        stats["legal_differences"] += bool(difference)
        start = time.perf_counter()
        if view["phase"] == "discard":
            counts = [0] * 5
            for _ in range(view["discard_required"]):
                a, win = player.decide(games, view["discard_required"])
                counts[TO_ENGINE.index(a - duel.DISCARD)] += 1
                duel.step(games, [a])
            kind, args = "discard", counts
        else:
            a, win = player.decide(games)
            kind, args = site_move(a, topo)
            remote = vinco.match_remote(kind, args, view["actions"])
            if remote is None:
                note(kind="untranslatable", wanted=[kind, args], difference=difference, phase=view["phase"])
                raise vinco.BridgeError(f"site does not offer {kind} {args}")
            args = remote["args"]
        note(kind="decision", revision=view["revision"], phase=view["phase"], move=[kind, args], win=round(win, 4),
             seconds=round(time.perf_counter() - start, 3), difference=difference, search=player.last)
        stats["decisions"] += 1
        player.release()
        match = client.act(game_id, view["revision"], kind, args)
        view = match["view"]
    summary = dict(kind="result", game_id=game_id, human=tracker.human, status=match.get("status"),
                   winner=view["winner"], players=view["players"], stats=dict(stats), belief_resets=tracker.belief.resets)
    note(**summary)
    out.close()
    return summary


def finished(record: Path):
    """The result row of a completed game, or None."""
    if not record.exists():
        return None
    lines = record.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[-1]) if lines and lines[-1].endswith("}") else {}
    return row if row.get("kind") == "result" else None


def main(argv=None):
    from catan_eval.openbots import LocalSite

    parser = argparse.ArgumentParser(description="Seat-swapped pairs of a duel network against a local bot.")
    parser.add_argument("--net", type=Path, required=True)
    parser.add_argument("--bot", required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bot-device", default="cpu")
    parser.add_argument("--search-s", type=float, default=0, help="search time limit per move, 0 for the bare network")
    parser.add_argument("--futures", type=int, default=32)
    parser.add_argument("--plans", type=int, default=0, help="compare this many whole turns instead of first moves")
    parser.add_argument("--player", type=Path, help="network that plays the search's futures (default: --net)")
    parser.add_argument("--judge", type=Path, help="network that scores their ends (default: --player)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 0 <= args.search_s <= 15:
        parser.error("thinking time must be at most 15 seconds")
    search = None
    if args.search_s:
        from catan_ml.duel_search import SearchConfig

        search = SearchConfig(seconds=args.search_s, futures=args.futures, plans=args.plans)
    args.out.mkdir(parents=True, exist_ok=True)
    settings, plan = vars(args).items(), args.out / "settings.json"
    settings = {k: str(v) for k, v in settings if k not in ("out", "pairs")}
    if plan.exists() and json.loads(plan.read_text(encoding="utf-8")) != settings:
        raise SystemExit(f"{args.out} holds a match with other settings")
    plan.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    player, site, rows = NetPlayer(args.net, args.device, search, 0, args.player, args.judge), LocalSite(args.bot, device=args.bot_device), []
    try:
        for seed in range(args.seed_start, args.seed_start + args.pairs):
            for human in (0, 1):
                record = args.out / f"{seed}-s{human}.jsonl"
                row = finished(record)      # a rerun continues the match
                if row is None:
                    if record.exists():      # broken off: kept aside and always played again, whoever was ahead
                        record.rename(record.with_suffix(f".broken{len(list(args.out.glob(record.stem + '.broken*')))}"))
                    site.seat(seed, human)
                    row = play(site, player, record, seed)
                    player.release()
                rows.append(row["winner"] == human)
                vp = [p["vp"] for p in row["players"]]
                print(f"{seed} seat {human}: {'WIN' if rows[-1] else 'loss'} {vp[human]}-{vp[1 - human]} {row['stats']}",
                      flush=True)
    finally:
        site.close()
    print(f"{args.net} vs {args.bot}: {sum(rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
