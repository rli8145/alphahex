# Rules implemented by the engine

AlphaHex plays a **two-player (1v1) variant** of the base game. This page
describes what `packages/catan_engine` enforces today and flags where it differs
from the standard rules. The engine is the single source of truth, and the web
client only renders `legal_actions` returned by the API.

## Game setup

| Item | Implementation | Standard rules |
| --- | --- | --- |
| Board | 19 hexes (4 lumber, 3 brick, 4 wool, 4 grain, 3 ore, 1 desert), 18 number tokens, randomized per seed | same |
| Board constraints | no adjacent equal numbers, no adjacent 6/8, and a "balance" score (resource pip spread, same-resource clustering). Rejection-sampled up to 10,000 attempts | 6/8 adjacency is a common house rule |
| Ports | 9 ports (4 generic 3:1, 5 resource 2:1), shuffled and rotated around the coast | same count |
| Robber | starts on desert | same |
| Dev deck | 14 knight, 5 VP, 2 road building, 2 year of plenty, 2 monopoly, shuffled | same |
| Starting player | random from the seed | same |
| Setup order | snake: A settle+road, B settle+road, B settle+road, A settle+road | same |
| Starting resources | from the second settlement only | same |

## Configuration (`GameConfig`)

| Field | Default | Notes |
| --- | --- | --- |
| `target_vp` | **15** | The 1v1 variant raises the target from 10 to 15 |
| `discard_limit` | **9** | Discard half when holding *more than 9* (standard: more than 7) |
| `friendly_robber` | **True** | A player with at most 2 visible VP can't be robbed or blocked |
| `balanced_dice` | False | Optional anti-streak nudge for repeated 7s |
| `year_of_plenty_single_on_shortage` | False | Owner override for variants that allow taking the bank's last resource card with Year of Plenty |

## Turn structure

`ROLL -> (DISCARD -> MOVE_ROBBER -> STEAL on a 7) -> MAIN -> END_TURN`

- **Production:** each matching hex creates demand of 1 per settlement and 2 per
  city. The robber blocks demand from players without friendly-robber protection.
  The bank totals demand for each resource across the roll. A shortage pays nobody
  when both players are owed that resource. A sole recipient receives the available
  cards up to their demand.
- **7:** each player with more than `discard_limit` cards discards half (rounded
  down), lowest player id first. The roller then moves the robber to a different
  hex and steals one random card from an eligible adjacent opponent.
- **MAIN actions:** build road / settlement / city, buy dev card, play one dev
  card, maritime trade (4:1, or a port's 3:1 / 2:1), end turn.

## Costs and pieces

Road = lumber + brick. Settlement = lumber + brick + wool + grain. City = 2 grain + 3 ore.
Dev card = wool + grain + ore. Pieces: 15 roads, 5 settlements, 4 cities. Building a
city returns the settlement piece.

The bank holds 19 of each resource minus the cards in both players' hands. Setup
payouts and maritime trades draw from available stock. Discards and costs return
cards to the bank. Steals and Monopoly transfer cards between hands. Observation
version 2 exposes the available piles in `bank_counts` keyed by resource name.

## Awards

- **Longest road** (2 VP): at least 5 connected segments. Opponent buildings break
  continuity (a route may end at one but not pass through it). The award transfers
  only to a strictly longer qualifying road, and a qualifying incumbent keeps it on a
  tie. A tie at first claim awards nobody. If nobody has 5+, the award is set aside.
- **Largest army** (2 VP): at least 3 played knights, with the same transfer rule.

## Development cards

- A card bought this turn can't be played this turn (`new_dev_cards` are promoted at `END_TURN`).
- At most one dev card per turn. VP cards count toward the total immediately and are never "played".
- **Knight:** move the robber and steal, encoded as one action with the hex and target.
- **Road building:** place up to 2 free roads, encoded as one action with an edge pair.
- **Year of plenty:** the variant defaults to taking two resources the bank can
  fully supply. One ore and one wool can supply a mixed pair. Two ore requires
  two ore in stock. The card is playable only when a full pair is available. The
  owner can enable `year_of_plenty_single_on_shortage` for a variant where the
  sole remaining resource card may be taken on its own. The engine offers each
  available multiset once in resource declaration order, with up to 15 choices.
- **Monopoly:** take all of one resource from the opponent.

## Winning

A player wins as soon as their *total* VP (visible + hidden VP cards) reaches
`target_vp` after an action taken during their own turn, or as soon as their turn begins
(checked right after `END_TURN`) if they already sit at the target. The check uses the
turn owner (`GameState.turn_owner()`), not the chooser: during `DISCARD` the discarder
chooses but the turn belongs to the player who rolled the 7. In `GAME_OVER` the turn
owner is the winner.

Serialized states carry `rules_version` (`catan_engine.state.RULES_VERSION`, currently 4).
A state without it is treated as version 1. Active saves under older rules require a new
game. Completed older saves can be read as summaries and retain their original holdings,
which may exceed 19 under the former unlimited bank. Version-2 summaries derive chance
counters from their action log. Version 3 and later store all three counters. Saves newer
than the supported version are rejected.

Simulators and trainers that hit their `max_turns` cap declare the VP leader the winner.
`turn_number` counts *half-turns* and increments on every `END_TURN`.

## Deviations and gaps vs. standard rules

| # | Behavior | Standard | Impact |
| --- | --- | --- | --- |
| R1 | The 19-card bank enforces aggregate production shortages and limits trades and Year of Plenty to available stock | 19 of each resource | Shared shortages pay nobody. Sole recipients receive available stock |
| R2 | Dev cards can only be played in `MAIN`, i.e. after rolling | Knights may be played before rolling | Minor strategic loss (pre-roll knight off your own hex) |
| R3 | No player-to-player trading | Domestic trade allowed | Intentional simplification for 1v1 |
| R4 | `PLAY_YEAR_OF_PLENTY` uses unordered multisets. The transition boundary accepts either pair order | One unordered choice | Search sees one action per available pair |
| R5 | Longest road: (a) ~~if the owner's road is cut and nobody has 5+ anymore, the owner keeps the card (kept at 3 segments)~~ fixed in T0.5: the award is cleared when nobody qualifies. (b) ~~a DFS that starts at an opponent-blocked node can go around a loop and continue through that node (loop + spur through an opponent settlement scored 7 instead of 6)~~ fixed in T0.4: a route may start at a blocked node but stops on every later arrival at one | The card is set aside when nobody qualifies. Roads never pass through an opponent's building | Wrong award and VP in loop positions. Fix planned in PLAN.md Phase 0 |
| R6 | Friendly-robber protection also stops the thief from placing the robber on a hex touching *their own* buildings while they have at most 2 VP | Friendly robber normally protects only the victim | Variant quirk. Document it or change it |
| R7 | Discard order is always lowest player id first, and the human (player 0) discards before the bot | Simultaneous | Cosmetic |
| R8 | `pending_road_building` exists in state and in `_main_actions`, but nothing ever sets it (dead code) | n/a | Can be reused to make road building a two-step action (see PLAN.md) |

## How to verify

```bash
python -m catan_engine.validation   # deterministic smoke checks: setup payout, robber,
                                    # dev timing, ports, discard flow, longest road
```

PLAN.md proposes a proper `pytest` suite, including property-based random-game
invariants and golden replays.
