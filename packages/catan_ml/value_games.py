"""Generate value-only game shards for the offline baseline."""

from catan_eval.arena import SUITES
from catan_eval.runner import play_game

from .dataset import TrainingDataset, split_game
from .recording import TrainingRecorder
from .schema import Split

PILOT_SUITE = "value-pilot"
VALUE_SUITE_SPLITS: dict[str, Split] = {PILOT_SUITE: "train"}


def generate_value_games(
    dataset: TrainingDataset,
    *,
    train_games: int = 128,
    eval_games: int = 64,
    start_seed: int = 30_000,
    agent: str = "greedy",
    max_turns: int = 200,
    stride: int = 4,
) -> dict[str, int]:
    """Write pilot games and return completed final VP margins from seat 0.

    Training seeds are consecutive from start_seed and outside all arena
    suites. Evaluation uses the first eval_games seeds of the heldout suite.
    Each game records one position per stride decisions, starting at
    runner_seed % stride. Margin labels are returned for optional in-process
    training and never added to T4.1 rows.
    """
    if train_games < 1 or not 1 <= eval_games <= len(SUITES["heldout"]):
        raise ValueError("generation needs positive train/eval counts within the heldout suite size")
    if start_seed < 0 or max_turns < 1 or stride < 1:
        raise ValueError("generation needs a nonnegative seed and positive turn cap and stride")
    train_seeds = range(start_seed, start_seed + train_games)
    for suite, arena_seeds in SUITES.items():
        if any(seed in train_seeds for seed in arena_seeds):
            raise ValueError(f"pilot training seeds overlap the arena {suite} seed suite")

    margins = {}
    for suite, seeds in ((PILOT_SUITE, train_seeds), ("heldout", SUITES["heldout"][:eval_games])):
        for seed in seeds:
            game_id = f"value/{agent}/cap-{max_turns}/stride-{stride}/{seed}"
            recorder = TrainingRecorder(game_id=game_id, seed=seed, board_suite=suite)
            result = play_game((agent, agent), seed=seed, max_turns=max_turns, on_action=recorder.on_action)
            if result.failure is not None:
                raise RuntimeError(f"pilot game {seed} failed: {result.failure}")
            dataset.append_game(
                recorder.game, recorder.finish(result)[seed % stride::stride],
                winner=result.winner, truncated=result.truncated,
            )
            if result.winner is not None:
                margins[game_id] = result.final_score[0] - result.final_score[1]
            split = split_game(recorder.game, suite_splits=VALUE_SUITE_SPLITS)
            print(f"{split} seed {seed}: {result.stop_reason.value}, {len(result.decisions)} decisions", flush=True)
    return margins
