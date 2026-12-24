# P6 | Rebuild: fast engine, graph network, GPU self-play

**Goal** (owner, 2026-12-21): beat VINCO, and bots stronger than VINCO.

[P5.4](../eval/P5.4-results.md) lost 0 of 50 to VINCO. The same champion
then lost 0 of 30 (1.5 s per move) to Clairo's network playing without
search. Its evaluation was the gap, and the Python engine (about 1,800
moves per second) was too slow to learn a better one by self-play.

## Parts

| Part | Where | Evidence |
| --- | --- | --- |
| Engine | `native/duel.cpp`, `catan_ml/duel.py` | About 3 million random moves per second on one core. Agrees with an independent simulator in legal moves, hands, points, awards and dice odds over 180 games (231,617 moves), and in legal moves over 2,000 fuzzed games (1,828,857 moves). |
| Site player | `catan_eval/duel_site.py` | All 5,504 of our decisions in the 50 recorded VINCO games: same legal moves, points and road lengths as the site, cards before the roll included. |
| Network | `catan_ml/duel_net.py` | Message passing over nodes, edges and tiles, 1.04M parameters. Exactly symmetric under the board's 12 rotations and reflections. |
| Training | `catan_ml/duel_train.py` | `imitate` fits labelled positions. `selfplay` is PPO on both seats, rewarded only for winning. From random weights it beat its start 88% after 40 updates. |
| Search | `catan_ml/duel_search.py` | Plays the network's best candidates forward on shared futures. See the results below. |
| Ladder | `catan_eval/openbots.py`, `tools/eval/duel_match.py` | Unlimited offline games against Clairo and Qatan under the site's rules. |

The engine includes two rules the Python engine lacks: development cards
before the roll, and Colonist's balanced dice. The dice law fits the
site's own rolls: −2.115 nats per roll over 3,810 rolls, against −2.287
for plain dice.

## Outside code and provenance

[Clairo](https://github.com/jho925/clairo) and
[Qatan](https://github.com/vkumud-q/Qatan) are GPL-3.0. They run in a
separate interpreter outside the repository. Nothing under `packages/` or
`native/` imports or copies them. The scripts in `tools/eval/` that import
them (`openbots_host.py`, `duel_mirror.py`, `duel_teacher.py`,
`duel_match.py`, `duel_fuzz.py`) are test tools for that interpreter.

The first network is **taught by Qatan's network**: it is trained on its
move distributions and win estimates before self-play begins. Every
checkpoint descended from it says so in its `provenance` field. Whether
such weights may be published under another licence is a decision for the
owner. A run from random weights needs no teacher.

## Results to 2026-12-23

All are exploratory. A score counts a win as 1 and a game that reaches the
turn cap as a half. `im64` is the 1.04M-parameter copy of Qatan's network,
trained on 4.6M positions. Every opponent here plays without search.

| Match | Games | Score |
| --- | --- | --- |
| `im64` against Clairo's network | 600 | .351 ± .035 |
| `im64` against Qatan's network | 600 | .332 ± .037 |
| `im64` with search against itself without | 60 (stopped early) | .692 ± .117 |
| `im64` with search against Qatan's network | 100 | .485 ± .103 |

**Self-play from `im64` made it worse in every setting tried.** Scores are
against the starting network. The settings are on branch
`ml/P6.7-luck-adjusted`.

| Setting | Update | Score |
| --- | --- | --- |
| First run | 100 | .405 ± .035 |
| Shorter credit (λ .8), eight times the samples per step | 100 | .439 ± .032 |
| Also sharpened at the start | 150 | .406 ± .032 |
| Only the win estimate trained | 100 | .453 ± .022 |
| Only the moves trained | 100 | .278 ± .020 |
| Separate win-estimate network, frozen | 100 | .455 ± .023 |

The cause is unknown. The starting win estimates are calibrated, and the
learning signal agrees with real results by kind of move. A separate
win-estimate network that keeps learning was not tested. Self-play is
parked in favour of a larger copy trained on 10M positions, plus search.

## Order of work

1. Label positions, imitate, and measure against both networks.
2. Self-play until the network beats both without search.
3. Add search and measure against both bots at full strength.
4. Preregister a VINCO benchmark. 48 of the 100 agreed games remain, so
   spend them only on a network that leads the offline ladder.
