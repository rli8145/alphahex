# Training guide

How to train the NN-guided MCTS agent and the heuristic weights, which files
are produced, and what to watch. The audit of this pipeline, with known defects
and the proposed redesign, is in [../PLAN.md](../PLAN.md#4-training-pipeline-audit).

## Reproduce the T4.7 self-play cycle

Use a clean local Git checkout, Python 3.12 and the training extra. From
the repository root in PowerShell, run

```powershell
python -m pip install -e ".[training]"
$env:PYTHONPATH=(Resolve-Path packages).Path
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -u -m catan_ml.cycle --workers 6
```

The command runs the [frozen first cycle](ml/T4.7-cycle1.md). Its boards
are allocated. New promotion decisions require a new protocol and fresh
seed ranges. The model-free MCTS incumbent must have no serving model.
The cycle produces a decision and leaves the web default untouched.

* Each gzip JSON self-play v1 game contains a T4.1 header and ordered
  positions. The chooser gets the full legal mask and canonical search
  visits on full searches. Cheap moves and shortcuts are value-only.
  Both seats get independent observations. A cap masks both outcomes.
  Validation counts rejected positions and refuses a damaged shard.
* The policy scorer uses soft cross-entropy and the value MLP uses
  binary cross-entropy on real outcomes. Leaf schema v3 appends production
  and road-frontier features to T4.3. A v1 manifest binds the two local
  format-2 JSON files by SHA-256. Neither file is a serving checkpoint.
* Under `data/training/t47-cycle1`, keep `games/`, both heads,
  `manifest.json`, `fit.json`, `arena/` and `summary.json` together.
  Game files, models, fit, paired game journals and summary publish by
  atomic replacement. Repeat the command after interruption. A complete
  fit is reused, and arena plans pin the revision, identity, settings and
  seeds. Unfinished pairs run again. For an independent reproduction use
  an empty `--root`. Never pool reruns with the original decision.

The legacy full-state trainer, JSONL writer and early promotion rule are
retired. Only historical evaluation and read-only compatibility helpers
remain in `train_mcts_nn`. Its `--eval-report` is descriptive.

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

## Legacy serving checkpoints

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

- The legacy evaluator and pinned registry reject incompatible files.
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

## Historical trainer throughput (this machine, 12 logical CPUs, 11 workers)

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
