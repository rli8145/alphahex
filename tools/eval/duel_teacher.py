"""Label positions from our engine with an open-source network's move distribution and win estimate.

Games run in native/duel.cpp and are mirrored move by move, with the same
dice, draws and steals, into the external engine that the network reads. The
legal moves of both engines are compared at every position. Run only with the
isolated interpreter. Output shards record the teacher, since a network
trained on them inherits its play.

With --student, our own network holds one seat of every game and the teacher
the other, both playing top moves as in a match. The teacher labels all of it,
so the student is corrected in the positions its own mistakes lead to.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import cppanatron as cpp
from catan_ml import duel, duel_net
from duel_mirror import KINDS, Mirror
from openbots_host import SETUP

SHARD_VERSION = 1


class Bridge:
    """Fixed maps between the two action tables and board layouts."""

    def __init__(self, spaces):
        self.probe = probe = Mirror(0)
        self.flat = np.array([self.slot(a) for a in spaces.space.actions], np.int64)
        self.tiles = {ours: t for t, ours in probe.tile_of.items()}
        self.options = [np.flatnonzero(self.flat == a) for a in range(duel.ACTIONS)]
        self.ports = []
        for coord, tile in probe.theirs.board.map.tiles.items():
            if tile.kind == cpp.TileKind.PORT:
                side = ["EAST", "SOUTHEAST", "SOUTHWEST", "WEST", "NORTHWEST", "NORTHEAST"].index(tile.port_direction.name)
                self.ports.append((tuple(coord), probe.topo.nodes[min(tile.edges[side])]))

    def slot(self, a):
        value = a.value
        if a.action_type == cpp.ActionType.PLAY_YEAR_OF_PLENTY and len([r for r in value if r is not None]) != 2:
            return -1
        try:
            return self.probe.index(a)
        except KeyError:
            return -1

    def mirror(self, game, seed):
        """The external engine's copy of a fresh game."""
        land = {self.tiles[t]: (None, None) if game["tres"][t] < 0 else (KINDS[game["tres"][t]], int(game["tnum"][t]))
                for t in range(19)}
        ports = {c: None if game["port"][n] == 6 else KINDS[game["port"][n] - 1] for c, n in self.ports}
        rules = {k: v for k, v in SETUP.items() if k != "number_placement"}
        theirs = cpp.Game.from_layout(2, land, ports, seed=int(seed), **rules)
        return cpp.FastGame(theirs, int(seed)), theirs.current_player_index


    def follow(self, fast, games, i, prior, a, mask):
        """Repeat move `a`, already made in games[i], with the same dice, card or theft."""
        slots = self.options[a]
        fast.act_flat(int(slots[0] if len(slots) == 1 else next(s for s in slots if mask[s])))
        while fast.chance_pending:
            seat = prior["cur"]
            if len(fast.chance_weights()) == 11:
                if a != duel.ROLL:      # a forced roll after a Knight, which their engine makes at once
                    prior, a = games[i].copy(), duel.ROLL
                    duel.step(games[i:i + 1], [duel.ROLL])
                fast.resolve(int(games[i]["last_roll"]) - 2)
            elif a == duel.BUY:
                fast.resolve(int(np.argmax(games[i]["fresh"][seat] - prior["fresh"][seat])))
            else:
                fast.resolve(int(np.argmax(games[i]["res"][seat] - prior["res"][seat])))


def load_teacher(name, device):
    from qatan.spaces import build_spaces

    spaces = build_spaces()
    if name == "qatan":
        import qatan
        from qatan.model import load_actor
        root = Path(qatan.__file__).resolve().parents[1] / "weights"
        files = root / "qatan_l3.pt", root / "qatan_opener.pt"
    else:
        import catanbot
        from catanbot.model import load_actor
        root = Path(catanbot.__file__).resolve().parents[1] / "weights"
        files = root / "ema_12000.pt", root / "ema_opener_12000.pt"
    nets = [load_actor(torch.load(f, map_location="cpu", weights_only=True), spaces).to(device).eval() for f in files]
    return spaces, nets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=("qatan", "clairo"), default="qatan")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--positions", type=int, required=True)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--shard", type=int, default=200_000)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--random", type=float, default=0.02, help="chance of a random legal move, for variety")
    parser.add_argument("--student", type=Path, help="our network, to hold one seat of every game")
    parser.add_argument("--decided", type=float, default=1.0, help="share kept of positions the teacher gives over 98%% or under 2%%")
    args = parser.parse_args()
    from qatan.spaces import ObsBuffers, obs_version

    args.out.mkdir(parents=True, exist_ok=True)
    device, n = "cuda" if torch.cuda.is_available() else "cpu", args.batch
    spaces, (main_net, opener) = load_teacher(args.teacher, device)
    version = obs_version(main_net)
    bridge, rng = Bridge(spaces), np.random.default_rng(args.seed)
    flat = torch.as_tensor(np.where(bridge.flat < 0, duel.ACTIONS, bridge.flat), device=device)
    buf = ObsBuffers(n, spaces.size, version)
    student = duel_net.load(args.student, device)[0] if args.student else None
    ours = duel.Buffers(n)
    # A rerun adds shards with new games after the ones already there.
    shard = len(list(args.out.glob(f"{args.teacher}-{args.seed}-*.npz")))
    base = args.seed * 10**9 + shard * 10**6
    rng = np.random.default_rng((args.seed, shard)) if shard else rng
    games, serial = duel.new_games(np.arange(n) + base), n
    duel.printed_ports(games)      # the external map has one port layout
    theirs = []
    for i in range(n):
        fast, first = bridge.mirror(games[i], serial + i)
        games[i]["first"] = games[i]["cur"] = games[i]["turn_seat"] = first
        theirs.append(fast)
    ids = np.arange(n)
    store, results, made, t0 = [], {}, 0, time.time()
    args.positions -= shard * args.shard
    print(f"{shard} shards already there", flush=True)

    def flush():
        nonlocal store, shard
        if not store:
            return
        state, policy, value, gid = (np.concatenate(x) for x in zip(*store))
        won = np.array([results.get(g, -1) for g in gid], np.int8)
        np.savez(args.out / f"{args.teacher}-{args.seed}-{shard:03d}.npz", version=SHARD_VERSION, teacher=args.teacher,
                 engine=duel.DUEL_VERSION, state=state.view(np.uint8).reshape(len(state), -1), policy=policy,
                 value=value, winner=won, game=gid)
        store, shard = [], shard + 1

    while made < args.positions:
        seats = games["cur"].astype(np.int64)
        cpp.encode_fast_batch(theirs, seats.tolist(), buf.tiles, buf.nodes, buf.edges, buf.players, buf.glob, buf.mask,
                              None, 2, version)
        mine = duel.legal(games)
        seen = np.zeros((n, duel.ACTIONS + 1), np.uint8)
        np.maximum.at(seen.T, np.where(bridge.flat < 0, duel.ACTIONS, bridge.flat), buf.mask.T)
        if not np.array_equal(seen[:, :duel.ACTIONS], mine):
            bad = int(np.flatnonzero((seen[:, :duel.ACTIONS] != mine).any(1))[0])
            raise SystemExit(f"legal moves differ in phase {duel.PHASES[games[bad]['phase']]}: "
                             f"{np.flatnonzero(seen[bad, :-1] != mine[bad])}")
        x = {k: torch.as_tensor(getattr(buf, k)).to(device) for k in ("tiles", "nodes", "edges", "players", "glob")}
        mask = torch.as_tensor(buf.mask).to(device).bool()
        with torch.no_grad():
            out = main_net(**x, mask=mask)
            logits, win = out[0].masked_fill(~mask, -1e9), torch.sigmoid(out[2])
            setup = torch.as_tensor(games["phase"] < 2, device=device)
            if setup.any():
                pick = {k: v[setup] for k, v in x.items()}
                logits[setup] = opener(**pick, mask=mask[setup])[0].masked_fill(~mask[setup], -1e9)
            p = torch.zeros(n, duel.ACTIONS + 1, device=device).index_add_(1, flat, logits.softmax(-1))[:, :duel.ACTIONS]
            play = (p.clamp_min(1e-12).log() / args.temperature).masked_fill(torch.as_tensor(mine, device=device) == 0, -1e9)
            actions = torch.multinomial(play.softmax(-1), 1)[:, 0].cpu().numpy()
            if student is not None:
                actions = play.argmax(-1).cpu().numpy()
                rows = np.flatnonzero(games["cur"] == ids % 2)
                if len(rows):
                    y = [torch.as_tensor(a, device=device) for a in ours.encode(games[rows], threads=2)]
                    legal = torch.as_tensor(mine[rows], device=device).bool()
                    actions[rows] = student(*y)[0].masked_fill(~legal, -1e9).argmax(-1).cpu().numpy()
        chosen = mine.sum(1) > 1       # forced moves teach nothing
        if args.decided < 1:
            chance = win.cpu().numpy()
            chosen &= (np.abs(chance - .5) < .48) | (rng.random(n) < args.decided)
        store.append((games[chosen].copy(), p.cpu().numpy()[chosen].astype(np.float16),
                      win.cpu().numpy()[chosen].astype(np.float32), ids[chosen].copy()))
        made += int(chosen.sum())
        wild = rng.random(n) < args.random
        for i in np.flatnonzero(wild):
            actions[i] = rng.choice(np.flatnonzero(mine[i]))
        before = games.copy()
        duel.step(games, actions)
        for i, a in enumerate(actions):
            bridge.follow(theirs[i], games, i, before[i], int(a), buf.mask[i])
        for i in np.flatnonzero((games["winner"] >= 0) | (games["turn"] >= 399)):
            results[int(ids[i])] = int(games[i]["winner"])
            serial += 1
            fresh = duel.new_games([base + serial])
            duel.printed_ports(fresh)
            fast, first = bridge.mirror(fresh[0], serial)
            fresh["first"] = fresh["cur"] = fresh["turn_seat"] = first
            games[i], theirs[i], ids[i] = fresh[0], fast, serial
        if sum(len(s[0]) for s in store) >= args.shard:
            flush()
            print(f"{made:,} positions, {len(results):,} games, {made / (time.time() - t0):,.0f}/s", flush=True)
    flush()
    print(f"done: {made:,} positions, {len(results):,} finished games, first-player wins "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
