# T3.5 equal-time search comparison

## Preregistered confirmation

The development screen on `dev2` 25410–25433 selected **`lookahead1`** at
65.6% averaged over its two matchups. The largest observed pair variance
was 0.1504 (MCTS vs greedy), implying 119 pairs. The T2.10 floor therefore
sets **123 pairs per matchup**. Play `lookahead1` vs `mcts`, `lookahead1`
vs `greedy` and `greedy` vs `mcts` on the same **`heldout2` 20500–20622**
boards (738 games). Freeze the code at `9c5fbe604dd03d51ed03c292bf5be0b9d1d37319`
with only these documentation changes for confirmation.

Give each seat 1.5 seconds per decision, with a 15 VP target, 300 turns
and 60,000 actions. Score a win as 1, either cap as 0.5 and a loss as 0.
Average both seat orders within each seed, then average seeds. Use the
arena's percentile bootstrap over whole pairs (2,000 draws, RNG seed 0).
Reuse boards across opponents without treating the matchups as independent.

### Selection and gates

Run a development gauntlet on the same 24 boards per matchup, then confirm one
finalist alongside both baselines. Rank the four non-baseline candidates by
their mean of the scores against greedy and default MCTS, breaking ties by
higher score against MCTS, then lower pooled p95. Screen results select the
finalist and sample size only.

On fresh heldout2 boards play the complete three-way panel. Either the
finalist or greedy can displace MCTS only by clearing **52.5%** (a practical
2.5 percentage point margin above parity) against **both** other agents.
Require the entire paired 95% interval above this threshold, reversing
the endpoints with 1 − score for B. A crossing or touching interval is
inconclusive. Each candidate must pass two one-sided tests at nominal 2.5%
each, so testing two candidates spends at most 5% by the union bound under
nominal coverage. Bootstrap coverage is approximate.

Size each matchup for a 62.5% alternative against 52.5% (the same 10-point
gap as 60% against parity). Use the larger of the T2.10 largest timed core
estimate (123 pairs) and the largest 60% sizing estimate from the screen.
Use the pilot normal approximation, two-sided 5% and 80% power per matchup.
This does not guarantee 80% joint power. Fix the sample before play, with
no interim stopping or extensions.

Require complete, error-free held-out games and replays, candidate p95 and
maximum below 1,500 ms in every phase, zero candidate deadline overruns and
runner fallbacks, and no increase in either turn or action caps against the
common third opponent compared with the incumbent. Also require no caps in
the direct match against the incumbent. If neither qualifies, retain MCTS
and report any latency violations even for the retained agent.
