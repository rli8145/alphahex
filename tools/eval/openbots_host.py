"""Host 1v1 games against open-source Catan bots, speaking the VINCO site's view format over stdio.

Run only with the isolated external interpreter: it imports the GPL-3.0
packages `cppanatron`, `qatan` and `catanbot`, which never enter our
packages. One JSON object per line. Requests:
  {"op": "create", "seed": N, "human": 0|1}   {"op": "act", "kind": K, "args": [...]}
Each reply is {"id", "view", "status", "events"}, as catan_eval.vinco reads it.
"""

import argparse
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cppanatron as cpp
import torch

A, P = cpp.ActionType, cpp.ActionPrompt
# Site order: Brick, Wood, Sheep, Wheat, Ore. Engine order: wood, brick, sheep, wheat, ore.
RES = [cpp.Resource.BRICK, cpp.Resource.WOOD, cpp.Resource.SHEEP, cpp.Resource.WHEAT, cpp.Resource.ORE]
DEV = [cpp.DevelopmentCard.KNIGHT, cpp.DevelopmentCard.VICTORY_POINT, cpp.DevelopmentCard.ROAD_BUILDING,
       cpp.DevelopmentCard.YEAR_OF_PLENTY, cpp.DevelopmentCard.MONOPOLY]
RULES = {"avoid_adjacent_red": True, "bank_visible": False, "dice_profile": "colonist_public_2024",
         "discard_limit": 9, "friendly_robber": True, "friendly_robber_min_public_vp": 3,
         "name": "colonist-1v1-public-2024", "shortage_policy": "all_or_none", "victory_points": 15}
SETUP = dict(map_type=cpp.MapType.BASE, vps_to_win=15, discard_limit=9, friendly_robber=True,
             balanced_dice=True, official_rules=True, number_placement=cpp.NumberPlacement.SPIRAL_RANDOM_CORNER)
SIDES = ["EAST", "SOUTHEAST", "SOUTHWEST", "WEST", "NORTHWEST", "NORTHEAST"]
CORNERS = ((0, -2), (1, -1), (1, 1), (0, 2), (-1, 1), (-1, -1))   # N, NE, SE, S, SW, NW in site units


def cards(mapping, order):
    """Counts in `order` from the engine's mapping or fixed-order sequence."""
    if hasattr(mapping, "get"):
        return [int(mapping.get(k, 0)) for k in order]
    values = list(mapping)
    kinds = list(cpp.Resource) if order is RES else list(cpp.DevelopmentCard)
    return [int(values[kinds.index(k)]) for k in order]


class Table:
    def __init__(self, bot, seed, human, serial):
        self.bot, self.human, self.id = bot, human, f"local-{serial}"
        self.game = cpp.Game(2, seed=seed, **SETUP)
        topo = cpp.graph_topology(self.game)
        self.tiles = [tuple(t) for t in topo["tiles"]]
        self.edges = [tuple(sorted(e)) for e in topo["edges"]]
        self.tile_nodes = [list(map(int, ns)) for ns in topo["tile_nodes"]]
        positions = {}
        self.hexes = []
        for (x, _, z), nodes in zip(self.tiles, self.tile_nodes):
            cx, cy = 2 * x + z, 3 * z
            self.hexes.append([cx, cy])
            for node, (dx, dy) in zip(nodes, CORNERS):
                here = [cx + dx, cy + dy]
                if positions.setdefault(node, here) != here:
                    raise ValueError("inconsistent corner order")
        self.nodes = [positions[n] for n in range(54)]
        self.log, self.revision, self.last_roll = [], 0, None
        self.sent = 0
        self.dice = random.Random(f"dice-{seed}")

    # --- state ---
    def hand(self, seat):
        return cards(self.game.player(seat).resources, RES)

    def devs(self, seat):
        return cards(self.game.player(seat).development_cards, DEV)

    def phase(self):
        g = self.game
        prompt = g.current_prompt
        if g.winning_player_index is not None:
            return "terminal"
        if prompt == P.BUILD_INITIAL_SETTLEMENT:
            return "setup_settlement"
        if prompt == P.BUILD_INITIAL_ROAD:
            return "setup_road"
        if prompt == P.DISCARD:
            return "discard"
        if prompt == P.MOVE_ROBBER:
            return "robber"
        if g.is_road_building:
            return "free_road"
        return "main" if g.player(g.current_player_index).has_rolled else "pre_roll"

    def site_action(self, a):
        k, v = a.action_type, a.value
        if k == A.BUILD_SETTLEMENT:
            return "build_settlement", [int(v)]
        if k == A.BUILD_CITY:
            return "build_city", [int(v)]
        if k == A.BUILD_ROAD:
            return "build_road", [self.edges.index(tuple(sorted(v)))]
        if k == A.MOVE_ROBBER:
            return "move_robber", [self.tiles.index(tuple(v[0]))]
        if k == A.MARITIME_TRADE:
            return "bank_trade", [RES.index(v[0]), RES.index(v[-1])]
        if k == A.PLAY_YEAR_OF_PLENTY:
            return "play_year_of_plenty", sorted(RES.index(r) for r in v if r is not None)
        if k == A.PLAY_MONOPOLY:
            return "play_monopoly", [RES.index(v)]
        if k == A.DISCARD_RESOURCE:
            return "discard_one", [RES.index(v)]
        return {A.ROLL: "roll", A.END_TURN: "end_turn", A.BUY_DEVELOPMENT_CARD: "buy_dev",
                A.PLAY_KNIGHT_CARD: "play_knight", A.PLAY_ROAD_BUILDING: "play_road_building"}[k], []

    def legal(self):
        """Site moves to engine actions. A robber move steals whenever it can."""
        table = {}
        for a in self.game.playable_actions:
            key = self.site_action(a)
            key = key[0], tuple(key[1])
            if a.action_type == A.MOVE_ROBBER and key in table and a.value[1] is None:
                continue
            table[key] = a
        return table

    def execute(self, action):
        g, seat = self.game, self.game.current_player_index
        kind, args = self.site_action(action)
        before, held = [self.hand(0), self.hand(1)], self.devs(seat)
        text = kind
        if kind == "roll":
            # Draw the total here from the engine's own balanced-dice law, so the log can state it.
            total = self.dice.choices(range(2, 13), weights=list(g.roll_probabilities()))[0]
            first = max(1, total - 6)
            g.execute(action, dice=(first, total - first))
            self.last_roll, text = total, f"Rolled {total}"
        else:
            g.execute(action)
        after = [self.hand(0), self.hand(1)]
        deltas = [[b - a for a, b in zip(x, y)] for x, y in zip(before, after)]
        hidden = seat != self.human and kind in ("play_year_of_plenty", "discard_one")
        if hidden:
            deltas[seat] = None
        event = dict(seat=seat, kind=kind, args=None if hidden else args, text=text,
                     deltas=None if kind == "move_robber" else deltas)
        if kind == "buy_dev" and seat == self.human:
            event["card"] = [b - a for a, b in zip(held, self.devs(seat))].index(1)
        return event

    def push(self, event):
        # The site reports one discard event with every card.
        if event["kind"] == "discard_one":
            last = self.log[-1] if self.log else None
            if last and last["kind"] == "discard" and last["seat"] == event["seat"] and last.get("open"):
                if event["args"] is not None:
                    last["args"][event["args"][0]] += 1
                    last["deltas"] = [[a + b for a, b in zip(x, y)] for x, y in zip(last["deltas"], event["deltas"])]
                return
            args = None if event["args"] is None else [int(i == event["args"][0]) for i in range(5)]
            event = dict(event, kind="discard", args=args, open=True)
        elif self.log:
            self.log[-1].pop("open", None)
        self.revision += 1
        self.log.append(dict(event, revision=self.revision, actor="You" if event["seat"] == self.human else "BOT"))

    def bot_moves(self):
        while self.game.winning_player_index is None and self.game.current_player_index != self.human:
            action, _ = self.bot.choose(self.game)
            self.push(self.execute(action))

    def act(self, kind, args):
        if self.game.current_player_index != self.human:
            raise ValueError("not the client's turn")
        if kind == "discard":
            for r, n in enumerate(args):
                for _ in range(n):
                    self.push(self.execute(self.legal()["discard_one", (r,)]))
        else:
            self.push(self.execute(self.legal()[kind, tuple(args)]))
        self.bot_moves()
        if torch.cuda.is_initialized():      # the client shares the card
            torch.cuda.empty_cache()

    def view(self):
        g, phase = self.game, self.phase()
        me = self.human
        mine = g.current_player_index == me and phase != "terminal"
        players = []
        for seat in (0, 1):
            p = g.player(seat)
            row = dict(seat=seat, public_vp=int(p.victory_points),
                       vp=int(p.actual_victory_points if seat == me or phase == "terminal" else p.victory_points),
                       resources=sum(self.hand(seat)), dev_cards=sum(self.devs(seat)),
                       knights=cards(p.played_development_cards, DEV)[0], road_length=int(p.longest_road_length),
                       longest_road=bool(p.has_road), largest_army=bool(p.has_army))
            if seat == me:
                row["resource_hand"] = self.hand(seat)
            players.append(row)
        held = self.devs(me)
        bought = [0] * 5   # this turn, not playable yet
        for e in reversed(self.log):
            if e["kind"] == "end_turn":
                break
            if e["kind"] == "buy_dev" and e["seat"] == me:
                bought[e["card"]] += 1
        old = [h - b for h, b in zip(held, bought)]
        b = g.board
        buildings, levels = [-1] * 54, [0] * 54
        roads = [-1] * 72
        for seat in (0, 1):
            p = g.player(seat)
            for n in p.settlements:
                buildings[n], levels[n] = seat, 1
            for n in p.cities:
                buildings[n], levels[n] = seat, 2
            for e in p.roads:
                roads[self.edges.index(tuple(sorted(e)))] = seat
        resources, numbers, ports = [], [], []
        for coord in self.tiles:
            t = b.map.tile_at(coord)
            resources.append(None if t.resource is None else RES.index(t.resource))
            numbers.append(int(t.number or 0))
        for coord, t in b.map.tiles.items():
            if t.kind == cpp.TileKind.PORT:
                ports.append(dict(nodes=sorted(map(int, t.edges[SIDES.index(t.port_direction.name)])),
                                  ratio=3 if t.resource is None else 2,
                                  resource=None if t.resource is None else RES.index(t.resource)))
        legal = self.legal() if mine else {}
        rates = [4] * 5
        for port in ports:
            if any(buildings[n] == me for n in port["nodes"]):
                for r in range(5):
                    if port["resource"] in (None, r):
                        rates[r] = min(rates[r], port["ratio"])
        return dict(
            id=self.id, revision=self.revision, human=me, phase=phase, turn=int(g.num_turns),
            decision_player=int(g.current_player_index), last_roll=self.last_roll, winner=g.winning_player_index,
            truncated=False, thinking=False, dev_old=old, dev_new=bought, trade_ratios=rates,
            discard_required=sum(self.hand(me)) // 2 if phase == "discard" and mine else 0,
            board=dict(hex_positions=self.hexes, node_positions=self.nodes, hex_nodes=self.tile_nodes,
                       edge_nodes=[list(e) for e in self.edges], resources=resources, numbers=numbers, ports=ports,
                       roads=roads, buildings=buildings, levels=levels,
                       robber=self.tiles.index(tuple(b.robber_coordinate))),
            actions=[] if phase == "discard" else [dict(kind=k, args=list(a)) for k, a in legal],
            rules=RULES, players=players, log=self.log[-80:])

    def reply(self):
        view = self.view()
        events = self.log[self.sent:]
        self.sent = len(self.log)
        done = view["winner"] is not None
        if done:
            events = events + [dict(event="result", won=view["winner"] == self.human, reason="victory")]
        return dict(id=self.id, view=view, status="victory" if done else "active", events=events)


def load(spec, device):
    """`qatan:PRESET` or `clairo:PRESET` with their own presets, or either with `search=TEXT`."""
    package, _, preset = spec.partition(":")
    if package == "qatan":
        from qatan import load_qatan_bot
        return load_qatan_bot(preset=preset, device=device)
    if package == "clairo":
        import catanbot
        from catanbot.player import Bot
        weights = Path(catanbot.__file__).resolve().parents[1] / "weights" / "ema_12000.pt"
        from catanbot.web.server import PRESETS
        # Its own presets (v53 is full strength) also set the opening search.
        own = {p["id"]: p for p in PRESETS}.get(preset)
        search = own["search"] if own else {"light": "light,guess=0"}.get(preset, preset)
        opening = (20, 6, 6, 4) if own is None else tuple(map(int, own["opening"].split(","))) if own["opening"] else None
        return Bot(str(weights), search=search, opening=opening, device=device)
    raise ValueError(f"unknown bot {spec}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        bot = load(args.bot, args.device)
    print(json.dumps({"ready": args.bot}), flush=True)
    table, serial = None, 0
    for line in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                request = json.loads(line)
                if request["op"] == "create":
                    serial += 1
                    table = Table(bot, request["seed"], request["human"], serial)
                    table.bot_moves()
                elif request["op"] == "act":
                    table.act(request["kind"], request["args"])
                reply = table.reply()
        except Exception as exc:
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
