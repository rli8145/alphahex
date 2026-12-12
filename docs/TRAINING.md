# Training guide

How to train the NN-guided MCTS agent and the heuristic weights, which files
are produced, and what to watch. The audit of this pipeline, with known defects
and the proposed redesign, is in [../PLAN.md](../PLAN.md#4-training-pipeline-audit).

> **Status (2026-12-05):** no checkpoint compatible with the current 95-feature
> encoder exists. The last current-version run (`exact_policy_tactical_v2`)
> stopped during the first cycle's evaluation, after 12 self-play games. All
> archived checkpoints in `checkpoints/` use the legacy 87-feature encoder and
> can't load. Until a checkpoint passes the gates, every MCTSBot (web, simulator,
> baseline) runs heuristic-only.

## Setup

```bash
python -m pip install -e ".[training]"     # base deps + PyTorch (CUDA used if available)
```

or use Docker (`docker compose build train`), which bind-mounts `data/` and
`packages/catan_bots/` so checkpoints persist on the host.

## Commands

```bash
# one self-play -> train -> gate cycle with the offline profile
python -m catan_bots.train_mcts_nn --profile offline --seed 0

# keep cycling until Ctrl-C (learning rate decays 0.995x per cycle)
python -m catan_bots.train_mcts_nn --profile offline --continuous --seed 0

# smoke test: random-init net, 1 tiny game
python -m catan_bots.train_mcts_nn --profile quick --smoke --seed 0

# evaluate a checkpoint file against the live one
python -m catan_bots.train_mcts_nn --evaluate-candidate path/to/ckpt.json --eval-games 40
```

`--eval-report` evaluates `--output` against `--opponent-checkpoint` when
provided. Otherwise it selects the newest verified history checkpoint with
matching board rules, then the newest other verified history checkpoint, then
the heuristic baseline. Unreadable or incompatible history files are logged
and skipped.

Useful flags: `--workers N` (default cpu-1), `--games`, `--iterations`,
`--rollout-depth`, `--branch-limit`, `--eval-games`, `--buffer-samples`,
`--dataset-max-games` (default 4000), `--fresh`, `--lr-decay`, `--no-dataset`,
`--output` (default `packages/catan_bots/mcts_value_network.json`).

## Observation-only value experiment

T4.3 fits a value-only model and compares it with visible-VP logistic,
visible-VP-plus-production logistic, and a linear fit on the MLP's full inputs.
The command below generates the fixed-seed greedy pilot and saves an offline
checkpoint and a calibration summary under `data/training/`.

```bash
python -m catan_ml.value_baseline --generate --dataset data/training/t43-value-control-pilot --checkpoint data/training/t43-value-control.json --summary data/training/t43-value-control.summary.json
```

With existing T4.1 shards, omit `--generate` and set `--dataset` to the shard
directory. Cap-truncated games contribute to dataset counts and have no target
in the comparison. The optional `--margin-weight` defaults to zero and uses
real final VP margins from the same `--generate` run when enabled. The margin
head is used during training only. See the [T4.3 report](ml/T4.3-value-baseline.md)
for the data, feature definitions and reliability bins.

## Observation-only policy experiment

T4.4 fits a scorer over the legal actions and a flat spatial network over the
522 policy labels, and compares their agreement with a teacher on held-out
games. The command below generates the fixed-seed pilot (into an empty
directory), saves two offline checkpoints and writes the summary and report.

```bash
python -m catan_ml.policy_baseline --generate --workers 4 --dataset data/training/t44-policy-pilot --output-dir data/training/t44-policy --summary data/training/t44.summary.json --report data/training/t44.md
```

With existing T4.1 shards, omit `--generate`. Rows need fair `search_visits` or
`heuristic_imitation` targets, and the splits must use the suites in
`catan_ml/policy_games.py`. `--symmetry` expands the training split with the 12
board symmetries (off by default, about 12 times the memory and time). The
pilot imitates the registered greedy agent, which decides from the seat
observation, since no search agent records fair visit counts yet. See the
[T4.4 report](ml/T4.4-action-scorer.md).

Policy checkpoints are format 2 with `kind: "offline_policy_network"` and
observation features. Load them with `catan_ml.policy_model.load_policy_model`.
The live MCTS loader rejects them. The opt-in T4.6 `policy` and
`prior-mcts` arena agents load scorer checkpoints explicitly. Bump
`ACTION_FEATURE_VERSION`, `ACTION_ENCODING_VERSION` or `FLAT_FEATURE_VERSION` in
`catan_ml/policy_checkpoint.py` when an input or the way an action splits into
components changes meaning. `tests/ml/test_action_features.py` fails until you
do; re-record with `python tests/ml/policy_encoding_golden.py`.

## Fair imitation pilot

The [T4.6 report](ml/T4.6-pilot.md) gives the exact replay and training
commands, data splits and frozen decision rule. Use `catan_ml.pilot_games`
to generate the shards and `catan_ml.pilot_fit` for learning curves and
offline checkpoints. All four pilot agents require the training extra.
Pass a scorer checkpoint to `policy` or `prior-mcts`, or an observation
value checkpoint to `value` or `blend`. These agents never hot-reload.
The comparison left the web default unchanged.

## Profiles

| Setting | `quick` | `offline` |
| --- | --- | --- |
| self-play games / cycle | 1 | 12 |
| hidden units | 32 | 128 |
| epochs / lr / l2 | 1 / 0.02 / 1e-4 | 4 / 0.015 / 1e-4 |
| MCTS iterations / rollout depth / branch limit | 1 / 1 / 3 | 12 / 5 / 8 |
| max half-turns | 120 | 260 |
| gate games (each gate) | 0 | 20 (mirrored, early stop) |
| replay samples | 0 | 3,000 |
| historical opponent rate / pool | 0 / 0 | 25% / 6 |

The **web bot uses different settings** (`MCTSBot()` defaults: 4 / 6 / 6).
Checkpoints are gated at 12 / 5 / 8 and served at 4 / 6 / 6.

## Artifacts

| Path | What |
| --- | --- |
| `packages/catan_bots/mcts_value_network.json` | live checkpoint (gitignored, **excluded from the Vercel bundle**) |
| `data/training/selfplay.jsonl` | one JSON line per game: features, value target, argmax policy label, full visit distribution (stored but unused by training) |
| `data/training/checkpoints/` | accepted checkpoints (last 12) used as the historical-opponent pool |
| `data/training/leaderboard.json` | last 20 cycle results |
| `data/training/logs/train.out.log` | JSON-lines progress log (continuous mode) |
| `data/training/logs/train_metrics.csv` | one row per cycle |

## Versioned dataset splits

Use `TrainingDataset.read(split=...)` for training and evaluation splits. It
groups all games connected by a shared `pair_id` or `(board_suite, runner_seed)`
before applying `recent_games`. Any arena held-out seed sends the whole group
to eval. Suite overrides resolve in `eval`, `val`, `train` order. Otherwise the
smallest `(board_suite, runner_seed)` in the group determines its 80/10/10
train, validation, or eval bucket using the original seed hash.

Publish both members of each pair before consuming the dataset, and check
`rejected_headers` before using a split. A late held-out partner can move
previously published games into eval. An unreadable header can hide a link or
held-out seed until the shard is restored. Use the same completed dataset for
all partitions in a training and evaluation run.

## Checkpoint lifecycle

```text
bootstrap (random init)
   |  cycle: self-play with incumbent -> train candidate
   v
candidate --gate 1: beats incumbent (wins > losses over <= 20 mirrored games)
          --gate 2: beats heuristic-only MCTS (same rule)
   |                                   |
 accepted                            rejected
   |                                   |
 save candidate, serving_ready=true    re-save incumbent (keeps its serving_ready)
 add to history pool
```

The web server checks the live file's modification time and size on every bot
move. A verified checkpoint is served when `training.serving_ready` is true.
After a retryable I/O failure it retries on the next move. Further failures,
incomplete JSON, and weight digest mismatches wait one second between retries
of the same file signature and log once for that signature. A signature change
allows an immediate read. An incompatible checkpoint is retried only after the
signature changes.

## Checkpoint compatibility

Checkpoints use format 2 (`catan_ml/checkpoint.py`). Besides the weights they
record the ordered feature and policy-label names, rules, observation and
training-data versions, tensor shapes, a SHA-256 digest of the weights, the
inference dtype and the training metadata. A file that differs from the running
code in any of these, or has non-finite weights, is rejected with a
`CheckpointError` naming the mismatch. Files without this metadata (all earlier
checkpoints) have no converter.

- Trainer and agent registry (`mcts` without reload): raise. If the live file is
  rejected, `train_mcts_nn` stops without overwriting it; pass `--fresh` to
  replace it.
- Live games (`/games/new`): each game pins its agent and model at creation
  (`mcts` without reload). A rejected file makes `/games/new` log the error and
  return 503 without the details. A model published mid-match reaches only games
  created after it. `/bots/version` describes the file on disk and reports the
  error as `checkpoint_error`.
- Default `MCTSBot()` (direct use, outside the registry): logs the error and
  plays heuristic-only. A rejected publish during hot reload keeps the network
  already loaded.
- `/games/bot-match` with an `mcts` bot (the default): no fallback. It logs the
  error and returns 503 without the details.
- Historical-opponent pool: log the error and skip the file.

Names alone don't show a change of meaning. In `value_network.py`, bump
`FEATURE_SCHEMA_VERSION` when a feature keeps its name but changes meaning or
scaling, and `ACTION_LABEL_VERSION` when an action maps to a different label.
`tests/ml/test_encoding_golden.py` fails until you do; see
`tests/ml/encoding_golden.py` for re-recording.

The offline T4.3 encoder has its own feature schema version in
`catan_ml/observation_features.py`. Its format-2 checkpoints declare
`source: "observation"` and have a null action schema. Load them with
`catan_ml.observation_value.load_observation_value`. The MCTS checkpoint loader
expects the version-1 `full_state` feature schema and its existing policy head.
The golden test also pins observation vectors from both seats. If the offline
feature order or meaning changes, bump that encoder's `FEATURE_SCHEMA_VERSION`
and run `python tests/ml/encoding_golden.py`.

## Measured throughput (this machine, 12 logical CPUs, 11 workers)

- First `offline` cycle of the last run: **12 self-play games in 1,236 s**
  (about 20 min, about 35 games/hour), 4,950 training positions.
- Of those games, 3/12 hit the 260 half-turn cap, and the average game was
  about 223 half-turns.
- SGD on 7,950 examples took about 2 s. **Training compute is negligible.
  Self-play search is the bottleneck.**

## Heuristic weight tuning (train_mcts.py)

`python -m catan_bots.train_mcts --generations 20 --candidates 4 --games-per-candidate 6`
mutates `EvaluationWeights` and keeps the best candidate if it beats the
incumbent over `games-per-candidate` games. The archived result
(`checkpoints/heuristic/mcts_weights.json`) was accepted after **2 games**, and
its weights (own_vp 0.84 vs default 18) are probably noise. It isn't deployed:
production uses the defaults.

## What to watch while training

Once the redesigned pipeline in PLAN.md is in place, these are the signals
that matter (in priority order):

1. **Arena score vs fixed baselines** (random, heuristic MCTS, last accepted).
   Report it as Elo with a confidence interval, not raw wins.
2. Value-head calibration: Brier score / log loss on held-out *games*, not
   positions.
3. Policy top-1 agreement with search on held-out games, and policy entropy.
4. Self-play game length and the fraction of games hitting the turn cap.
   Stronger play should finish faster.
5. Self-play throughput (games/hour) and NN evaluations per second.
