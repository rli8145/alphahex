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
against the starting network. The settings are
options of `duel_train selfplay`.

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

## Results of 2026-12-25 and 2026-12-26

Also exploratory, and against networks that play without search. The 600-game
rows use the same 300 boards, the search rows the same first boards of another set.

| Network, no search | Labels | Qatan's network | Clairo's network |
| --- | --- | --- | --- |
| `im64`, 1.04M parameters | 4.6M | .364 ± .036 | .338 ± .035 |
| `im96`, 2.67M parameters | 10M | .398 ± .037 | .393 ± .038 |
| `im96d`, `im96` trained on | 18M, 8M of them from `im96`'s own games against the teacher | .463 ± .038 | .443 ± .039 |

| `im96` with search, against Qatan's network | Games | Score |
| --- | --- | --- |
| First moves, 24 futures of 6 turns | 200 | .468 ± .060 |
| 48 futures of 16 turns before turn 40 | 100 (stopped) | .435 ± .087 |
| Whole turns, 8 per decision | 100 (stopped) | .455 ± .094 |

**What limits the search is the win estimate, not the shape of the search.**
On 600 positions, moves were played out for 60 turns on 128 futures and the
result compared with short playouts. Real gaps between moves have a standard
deviation of .033 in win chance (.069 in turns 1 to 20, .019 after turn 50).
Playouts of two turns repeat well (reliability .88) but agree with the real
gaps only moderately (correlation about .45), and play no better than the
bare network (.489 ± .047 over 400 games).

Attempts to improve the estimate (`duel_value`, `duel_rank`):

| Trained on | Held-out result |
| --- | --- |
| Winners of 67,000 of our games, 118 positions each | Worse: it memorized games |
| Lambda returns, 11 positions per game | Log loss .5455 to .5419 |
| Ways of finishing the same turn, 10,000 groups | Correlation of gaps .242 to .338 |
| The same, 32,000 groups | .209 to .344 (another held-out set) |

The site slides its ports to ten places. Labels from the external engine
cover two of them (37 of the 50 VINCO games used the others). The win
estimate of `im64` is about as good on the unseen ones (log loss .343
against .328, each ± .017). Move quality there has not been measured.

## Results of 2026-12-26 to 2026-12-30

Exploratory again. There are now two separate lines of networks.

**Taught by Qatan, for private measuring only.** `im96e` is `im96d` trained on
with 8M more labels from its own games.

| Match | Games | Score |
| --- | --- | --- |
| `im96e` against Qatan's network, neither searching | 600 | .493 ± .038 |
| `im96e` against Clairo's network, neither searching | 600 | .448 ± .035 |
| `im96e` with search against the full Qatan bot | 40 | .40 (16 wins, 95% interval .26 to .55) |

The full Clairo bot has not been played.

**From random weights, the line meant for publishing.** It learns only from
its own games. No label, weight or game of another bot goes into it. Other
bots are used only as opponents that measure it. The network has the size of
`im64` (1.04M parameters), and `im64` is the yardstick.

| Self-play update | Score against `im64`, 1,600 games each |
| --- | --- |
| 1,000 | .261 |
| 2,000 | .311 |
| 3,000 | .343 |
| 5,000 to 8,000 | .392, .378, .380, .390 |
| 9,000 | .400 |
| 10,000 | .391 |

Update 9,000 scores .310 ± .040 against Qatan's network, .312 ± .038 against
Clairo's and .329 ± .023 against `im96e`. Strength has been flat since update
5,000: update 10,000 scores .502 ± .016 against update 8,000. Bigger steps
and a horizon counted in turns (`ml/P6.11-turn-horizon`) did not help.

The gap to `im64` is mostly in main-phase decisions after turn 50: letting
`im64` make those lifts .398 to .475. Why the network is weak there is not
known. An early guess, that it wastes cards, was not confirmed.

Search adds strength where self-play has stopped. Only the from-scratch
network (update 10,000) searches here, and `im64` does not:

| Playouts | Games | Score |
| --- | --- | --- |
| None | 1,600 | .391 |
| 8 futures of 2 turns | 400 | .479 ± .048 |
| 16 futures of 6 turns | 400 | .455 ± .048 |
| 24 futures of 6 turns, 3 rounds | 200 | .487 ± .065 |

So the next step is to train the network on the moves its own cheap search
prefers (`duel_expert`, then `duel_train imitate --start`), and to repeat.

### First round of learning from its own search

1.2M positions from its own games were labelled with 8 futures of 2 turns
(`duel_expert`, tau .007), and the network was trained on them for two epochs.
All rows are against the starting network, without search on its side.

| Player | Games | Score |
| --- | --- | --- |
| The label policy itself | 1,600 | .568 ± .022 |
| The search's own top move | 1,600 | .576 ± .023 |
| The network after training | 3,200 | .495 ± .014 |

After training it scores .410 ± .016 against `im64`, about as before. So the labels
are better than the network, but it did not learn them. The
labels are fairly repeatable: over 3,017 searched positions, two separate
labellings of the same choice correlate .67. What the network changed correlates only .15 with them.

### Why the labels were not learned

To grade networks without thousands of games, 7,858 searched positions from
held-out games got a separate 64-future, 2-turn search. A network's score is the
win chance its top moves gain over those of the starting network, in
points per searched move. The search uses the starting network's own win
estimate, so this measures agreement with that search, not strength itself.
It still orders known networks correctly (margins are at most .04):

| Top moves of | Gain | Known score |
| --- | --- | --- |
| Self-play update 2,000 / 3,000 | -.071 / -.048 | .311 / .343 against `im64` |
| Self-play updates 5,000 to 10,700, seven checks | -.023 to +.016 | flat |
| `im64` / `im96e` | +.068 / +.094 | stronger |
| The labels (8 futures) | +.333 | .568 against the starting network |
| Best listed move by the 64 futures (biased upward) | +.510 | not played |

Every way of training on the 1M labels stayed between +.01 and +.05:

- Four settings of the usual loss. The three best absorbed most on positions
  they had seen and little on new ones (.41 against .06 of the change in
  one case). All four scored .494 to .502 over 3,200 games.
- Four settings of a loss that is linear in the win chances
  (KL(new, start) minus the expected win / tau), meant to average out label noise. It did no better.

So this is limited by data. More labels should help slowly, and the labels
themselves are only 7 points better than the network. Labelling runs at 340
decisions per second because the GPU is full (58 evaluations per decision).

Self-play really has stopped since update 5,000.

## Why self-play is flat: results of 2026-12-30 and 2026-12-31

`self0` is the from-scratch network at self-play update 10,000. Exploratory,
3,200 games a row unless noted.

| Possible cause | Test | Result |
| --- | --- | --- |
| Steps too small since P6.10 | Three times the learning rate, two passes (`scratch6`) | .512, .485, .485, .485 (± .016) against `self0` after 200 to 800 updates. Not the cause |
| Network too small | `self0` copied into 96×5 (2.67M parameters, .501 ± .014 against `self0`), then trained on the same search labels | .495 ± .015 and .512 ± .014 against the copy. No clear gain |
| Poor win estimate | Log loss on 8,192 new games `self0` played with itself, winner as target | `self0` .3887, `im96e` .3883, `im64` .4010. Not the cause there. Positions its own play does not reach were not tested |
| Stuck in a style | A constant added to one kind of move (8 kinds, ±1 and ±3 nats), then 32 random mixes (1,600 games each), against plain `self0` | Best single .504 ± .011, best mix .507 ± .020, most large ones lose 1 to 5 points. No general habit to fix |
| Learning signal too weak | Gradients of 40 independent samples of 65,536 moves | See below |

`im96e` (private) scores about .68 against `self0`. It buys more cards (12.0
against 9.8 a game), builds fewer roads (9.7 against 11.4) and wins largest army
in 65% of games. Letting it make only the main-phase decisions lifts
`self0` from .325 to .434. Since no general habit explains this, the
edge is probably many small choices that depend on the position.

| Credit (λ) | Moves before signal equals noise |
| --- | --- |
| .97 | about 6.4M (rough: the signal is only two standard errors from zero) |
| .8 | 660,000 |
| .5 | 170,000 |

The from-scratch runs used .95 per move or .93 per turn, and
`scratch5` learned from about 57M moves. That is few multiples of the noise scale. The
newest weights also score .482 ± .015 (`scratch5`) and .462 ± .016
(`scratch6`) against their own running average, so noise costs strength
directly. Shorter credit alone did not help: 800 updates at .8 ended at .482
and .485 (± .015). A run at .5 was stopped after 60 updates, unmeasured.

### Two flaws in how moves were judged (P6.15)

`scratch6` also lost at sampled play, the play it was trained on (.462 ± .016
against `self0`). Weak signal would leave it level, so the signal itself was checked.

1. **Change of view.** Every decision was linked to the next one, whoever made
   it. The two players know different cards, so the change from one view to the
   other was credited to the move, mostly when a turn ended. Over 4,096
   finished games of `self0`, ending the turn compared with trading or
   building a road was mispriced by up to .9 points of win chance.
   `--credit own` links each player's decisions only to their own later ones.
2. **Hidden bad news.** The first version of that fix skipped moves without a
   later decision of the same player. Those often precede a long turn of the
   other player, so the win estimate became about 2 points too hopeful (main phase,
   no hidden point cards). `--tail` leaves out the last moves of every
   rollout, whatever happened in them. The estimates then agree with results to
   within about .4 points.

| From `self0`, 3,200 games a check | Checks against `self0` | Fresh boards | `im64` | `im96e` |
| --- | --- | --- | --- | --- |
| `self0` itself | | | .417 | .315 |
| Own view, 1,000 updates | .520 .514 .513 .509 .515 | .522 | .420 | .339 |
| Own view and tail, 600 double updates | .503 .515 .507 .508 .507 .505 | .500 | .431 | .325 |

All are ± .014 to .016. The gains are small at best, and both runs missed the
mark set beforehand (last two checks above .52). The flaws were real, but
removing them does not end the plateau of `self0`.

**The fixed trainer no longer harms a stronger network.** Every earlier trainer
made `im64` worse (.405 after 100 updates with the first one). With both fixes, smaller steps
(1e-4) and larger batches it scored .532, .529, .522, .536, .526 and .523 (± .016) against
its start over 300 updates. So `im64`'s level can be held by self-play, and
`self0`, which has the same size but learned everything under the flawed
credit, seems stuck in a worse place. This run was a diagnosis and stays private.

## Order of work

1. Start again from random weights with the fixed trainer (`fresh1`) and compare
   with the first run after the same number of decisions.
2. If it leads, continue it. If not, give it more varied practice or more compute.
3. Measure the from-scratch bot with search against both bots at full strength.
4. Preregister a VINCO benchmark. 48 of the 100 agreed games remain, so
   spend them only on a network that leads the offline ladder.
