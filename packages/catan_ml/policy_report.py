"""Render the T4.4 Markdown report from its summary JSON.

Every number in the report comes from the summary, and what it says about the
targets comes from the provenance of the rows that were read. Summaries of
another ``SUMMARY_VERSION`` are rejected. Regenerate an existing one
with ``python -m catan_ml.policy_report SUMMARY.json REPORT.md``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

# Version 2 reads target provenance per split instead of assuming the teacher.
SUMMARY_VERSION = 2
_TARGET_MEANINGS = {
    "search_visits": "soft targets, the root visit counts normalized over the legal set",
    "heuristic_imitation": "one-hot on the action the teacher chose",
}
_MODELS = (
    ("scorer", "Legal-action scorer"),
    ("flat", "Flat spatial MLP"),
    ("type_prior", "Action-type prior"),
    ("uniform", "Uniform over legal"),
)
_NAMES = dict(_MODELS)
_PHRASES = {"scorer": "the legal-action scorer", "flat": "the flat MLP", "type_prior": "the action-type prior"}
_DIFFERENCES = (("scorer", "flat"), ("scorer", "type_prior"), ("flat", "type_prior"))


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], *, align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    rule = ["---" if side == "l" else "---:" for side in align]
    lines = [header, rule, *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _top1(entry: dict, interval: bool = True) -> str:
    text = _percent(entry["value"])
    if interval:
        low, high = entry["ci95"]
        text += f" [{100 * low:.1f}, {100 * high:.1f}]"
    return text


def _loss(entry: dict, interval: bool = True) -> str:
    text = f"{entry['value']:.3f}"
    if interval:
        low, high = entry["ci95"]
        text += f" [{low:.3f}, {high:.3f}]"
    return text


def _points(entry: dict) -> str:
    low, high = entry["ci95"]
    return f"{100 * entry['value']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


def _nats(entry: dict) -> str:
    low, high = entry["ci95"]
    return f"{entry['value']:+.3f} [{low:+.3f}, {high:+.3f}]"


def _verdict(entry: dict, first: str, second: str, metric: str) -> str:
    """Word one paired difference according to whether its interval excludes zero."""
    low, high = entry["ci95"]
    label, higher_wins, show = {
        "top1": ("top-1 agreement", True, lambda e: _points(e) + " points"),
        "cross_entropy": ("cross-entropy", False, lambda e: _nats(e) + " nats"),
    }[metric]
    if low > 0 or high < 0:
        better = (low > 0) == higher_wins
        outcome = f"{first} did {'better' if better else 'worse'} than {second} on held-out {label}"
        text = f"{outcome} (difference {show(entry)}; the 95% interval excludes zero)."
        return text[0].upper() + text[1:]
    return (
        f"The held-out {label} difference between {first} and {second} is unresolved here "
        f"({show(entry)}; the 95% interval includes zero)."
    )


def _is_pilot(summary: dict) -> bool:
    """True only if every sample imitates the current pilot teacher."""
    teacher = summary["pilot_teacher"]
    expected = ("heuristic_imitation", teacher["agent_spec"], teacher["agent_digest"])
    return all(
        (source["teacher_type"], source["agent_spec"], source["agent_digest"]) == expected
        for split in summary["splits"].values() for source in split["provenance"]
    )


def _cell(value: str | None) -> str:
    return "—" if value is None else f"`{value}`".replace("|", "\\|")


def _target_text(summary: dict) -> dict[str, str]:
    """The sentences that depend on where the targets came from."""
    splits = summary["splits"]
    provenance = _table(
        ("Split", "Target type", "Teacher observation", "Agent spec", "Agent digest", "Samples"),
        [
            (
                title, source["teacher_type"], source["teacher_observation"], _cell(source["agent_spec"]),
                _cell(source["agent_digest"] and source["agent_digest"][:12]), f"{source['samples']:,}",
            )
            for key, title in (("train", "Train"), ("val", "Validation"), ("eval", "Held-out"))
            for source in splits[key]["provenance"]
        ],
        align="lllllr",
    )
    if _is_pilot(summary):
        teacher = summary["pilot_teacher"]
        return {
            "subject": "a fair greedy teacher",
            "nature": "These are imitation metrics.",
            "data": f"""Targets are one-hot imitation of `{teacher['agent_spec']}` version {teacher['version']}: the
registry's greedy heuristic in both seats, given only the chooser's observation.
It samples one hidden world from that observation per decision with its own RNG,
separate from the environment's chance, and scores the legal actions there. Its
choice depends only on the observation and that RNG, so rows are recorded as
`fair`. Search visit targets aren't available yet: the registered search agents
report visits per coarse label and don't declare how they observed the game, so
the recorder treats their rows as privileged.

{provenance}""",
            "limits": """- Agreement is with one heuristic that is itself weak and partly random: it
  samples hidden cards and chance outcomes, so some of its choices can't be
  predicted from the observation and cross-entropy has a floor above zero.
- Its discards follow a fixed resource order, and some action types are rare or
  absent in its games (see the table above). Results say little about those.""",
        }

    kinds = sorted({source["teacher_type"] for split in splits.values() for source in split["provenance"]})
    sources = {
        key: {tuple(source[field] for field in ("teacher_type", "agent_spec", "agent_digest"))
              for source in split["provenance"]}
        for key, split in splits.items()
    }
    lines = ["Target types and teachers are read from the rows' provenance:", ""]
    lines += [f"- `{kind}` rows: {_TARGET_MEANINGS[kind]}." for kind in kinds]
    if len(set().union(*sources.values())) > 1:
        lines += ["", "The rows come from more than one source, and every metric pools them."]
    if sources["train"] != sources["eval"]:
        lines += ["The training and held-out splits don't have the same sources."]
    nature = {
        ("search_visits",): "These are agreement metrics against search visit counts.",
        ("heuristic_imitation",): "These are imitation metrics.",
    }.get(tuple(kinds), "These are agreement metrics against a mix of visit counts and imitated actions.")
    return {
        "subject": "the recorded policy targets",
        "nature": nature,
        "data": "\n".join(lines) + "\n\n" + provenance,
        "limits": """- Agreement measures how closely the targets are reproduced, not whether they
  are good moves.
- Some action types may be rare or absent among the targets (see the table
  above). Results say little about those.""",
    }


def render_report(summary: dict, *, summary_name: str = "T4.4-action-scorer.summary.json") -> str:
    if summary.get("version") != SUMMARY_VERSION:
        raise ValueError(f"unsupported T4.4 summary version: {summary.get('version')!r}")
    targets = _target_text(summary)
    used = summary["used_heldout_seeds"]
    smoke = used["smoke_run"]
    next_seed = max(summary["splits"]["eval"]["last_seed"], used["pilot_last"]) + 1
    reused = ""
    if _is_pilot(summary) and summary["splits"]["eval"]["first_seed"] <= used["pilot_last"]:
        reused = "\n".join((
            "",
            "- This run's held-out seeds had already been scored by earlier runs of this task,",
            "  made before later fixes from review. No model setting was chosen from those results.",
        ))
    metrics, splits, models = summary["metrics"], summary["splits"], summary["models"]
    held = metrics["eval"]
    inputs, settings, versions = summary["inputs"], summary["settings"], summary["versions"]
    differences = summary["paired_differences"]
    generation = summary["generation"]

    headline = _table(
        ("Model", "Top-1 agreement [95% CI]", "Cross-entropy, nats [95% CI]", "Label top-1", "Label cross-entropy"),
        [
            (
                title, _top1(held[key]["top1"]), _loss(held[key]["cross_entropy"]),
                _top1(held[key]["label_top1"], False), _loss(held[key]["label_cross_entropy"], False),
            )
            for key, title in _MODELS
        ],
    )
    paired = _table(
        ("Model minus reference", "Top-1, points [95% CI]", "Cross-entropy, nats [95% CI]"),
        [
            (
                f"{_NAMES[a]} − {_NAMES[b]}", _points(differences[f"{a}_minus_{b}"]["top1"]),
                _nats(differences[f"{a}_minus_{b}"]["cross_entropy"]),
            )
            for a, b in _DIFFERENCES
        ],
    )
    conclusions = "\n".join(
        "- " + _verdict(differences[f"{a}_minus_{b}"][metric], _PHRASES[a], _PHRASES[b], metric)
        for a, b in _DIFFERENCES[:2] for metric in ("top1", "cross_entropy")
    )

    def breakdown(group: str, title: str) -> str:
        names = list(held["scorer"][group])
        rows = []
        for name in names:
            positions = held["scorer"][group][name]["positions"]
            cells = [name, f"{positions:,}"]
            for key, _ in _MODELS:
                entry = held[key][group][name]
                cells.append(
                    "—" if not positions else f"{_top1(entry['top1'], False)} / {_loss(entry['cross_entropy'], False)}"
                )
            rows.append(cells)
        return _table((title, "Positions", *(name for _, name in _MODELS)), rows)

    size_intervals = _table(
        ("Legal actions", "Scorer top-1 [95% CI]", "Flat top-1 [95% CI]"),
        [
            (
                name,
                *(
                    _top1(held[key]["by_legal_size"][name]["top1"])
                    if held[key]["by_legal_size"][name]["positions"] else "—"
                    for key in ("scorer", "flat")
                ),
            )
            for name in held["scorer"]["by_legal_size"]
        ],
    )

    unshared = summary["unshared_label_eval"]
    if unshared["positions"]:
        unshared_table = _table(
            ("Model", "Top-1 agreement [95% CI]", "Cross-entropy, nats [95% CI]"),
            [
                (title, _top1(unshared["metrics"][key]["top1"]), _loss(unshared["metrics"][key]["cross_entropy"]))
                for key, title in _MODELS
            ],
        )
        unshared_verdict = " ".join(
            _verdict(unshared["scorer_minus_flat"][metric], "the scorer", "the flat MLP", metric)
            for metric in ("top1", "cross_entropy")
        )
        unshared_results = "\n\n".join((unshared_table, unshared_verdict))
    else:
        unshared_results = "This subset is empty here, so there is nothing to compare on it."

    split_metrics = _table(
        ("Model", "Train top-1", "Train CE", "Validation top-1", "Validation CE", "Held-out top-1", "Held-out CE"),
        [
            (
                title,
                *(
                    cell
                    for split in ("train", "val", "eval")
                    for cell in (
                        _top1(metrics[split][key]["top1"], False),
                        _loss(metrics[split][key]["cross_entropy"], False),
                    )
                ),
            )
            for key, title in _MODELS
        ],
    )
    gaps = "; ".join(
        f"{_PHRASES[key]} {_loss(metrics['train'][key]['cross_entropy'], False)} → "
        f"{_loss(held[key]['cross_entropy'], False)}"
        for key in ("scorer", "flat")
    )
    seeds = _table(
        ("Model", "Seed", "Held-out top-1", "Held-out CE"),
        [
            (_NAMES[key], str(run["seed"]), _percent(run["eval"]["top1"]), f"{run['eval']['cross_entropy']:.3f}")
            for key in ("scorer", "flat") for run in summary["seed_runs"][key]
        ],
        align="lrrr",
    )
    search = _table(
        ("Model", "Hidden width", "Best epoch / run", "Validation training loss", "Chosen"),
        [
            (
                _NAMES[key], str(entry["hidden_size"]), f"{entry['best']['epoch']} / {entry['epochs_run']}",
                f"{entry['best']['validation_loss']:.4f}",
                "yes" if entry["hidden_size"] == models[key]["hidden_size"] else "",
            )
            for key in ("scorer", "flat") for entry in models[key]["hidden_search"]
        ],
        align="lrrrl",
    )
    refits = summary["flat_sensitivity"]
    sensitivity = _table(
        ("Learning rate", "Weight decay", "Best epoch / run", "Validation top-1", "Validation label CE"),
        [
            (
                f"{entry['learning_rate']}", f"{entry['weight_decay']}",
                f"{entry['best_epoch']} / {entry['epochs_run']}", _percent(entry["validation_top1"]),
                f"{entry['validation_label_cross_entropy']:.3f}",
            )
            for entry in refits
        ],
        align="rrrrr",
    )
    best_refit = min(entry["validation_label_cross_entropy"] for entry in refits)
    scorer_validation = metrics["val"]["scorer"]["label_cross_entropy"]["value"]
    data_rows = []
    for key, title in (("train", "Train"), ("val", "Validation"), ("eval", "Held-out")):
        split = splits[key]
        played = generation["splits"][key] if generation else None
        data_rows.append((
            title, f"{split['first_seed']}–{split['last_seed']}", f"{split['games']:,}",
            f"{played['capped_games']:,}" if played else "—",
            f"{played['unforced_decisions']:,}" if played else "—",
            f"{split['samples']:,}",
            f"{split['legal_size']['mean']:.1f} / {split['legal_size']['median']:.0f} / {split['legal_size']['max']:,}",
            _percent(split["targets_sharing_a_label"] / split["samples"]),
        ))
    data = _table(
        ("Split", "Runner seeds", "Games", "Capped", "Unforced decisions", "Samples",
         "Legal set mean / median / max", "Target shares a label"),
        data_rows,
    )
    types = sorted({name for split in splits.values() for name in split["target_action_types"]})
    type_table = _table(
        ("Top target's action type", "Train", "Validation", "Held-out"),
        [
            (name, *(f"{splits[key]['target_action_types'].get(name, 0):,}" for key in ("train", "val", "eval")))
            for name in types
        ],
    )
    prior = ", ".join(f"{name} {value:.2f}" for name, value in summary["type_prior"].items()) or "none"
    strides = (
        f"Training and validation keep one in {generation['train_stride']} unforced decisions of a game and "
        f"held-out one in {generation['eval_stride']}, starting at `runner_seed % stride`. Games stop at "
        f"{generation['max_turns']} turns. Capped games keep their policy targets."
        if generation else "The shards were generated separately."
    )
    timings = ", ".join(f"{name.removesuffix('_s').replace('_', ' ')} {value / 60:.1f} min"
                        for name, value in summary["timings_s"].items())
    environment = summary["environment"]
    symmetry = (
        "The training split was expanded with the 12 board symmetries."
        if settings["symmetry"] else "Symmetry augmentation was off (`--symmetry` enables it)."
    )

    return f"""# T4.4 legal-action scorer

<!-- Generated by catan_ml.policy_report from {summary_name}. Edit the generator, not this file. -->

Held-out agreement with {targets['subject']} on {held['scorer']['positions']:,} decisions
from {held['scorer']['games']} games, with the full numbers in [the summary]({summary_name}).
{targets['nature']} They say nothing about playing strength, no arena
games were run, and no bot loads either model.

## Held-out results

{headline}

Top-1 agreement is with the target's highest-weighted action, over the row's legal set.
Cross-entropy is over canonical action IDs. The label columns first merge
probability within each of the {inputs['labels']} policy labels. Intervals are
95% percentiles of {summary['bootstrap_samples']:,} bootstrap draws of whole held-out games.

{paired}

{conclusions}

The intervals cover which held-out games were drawn. They exclude training-seed
and training-data variation. The seed table below shows refits on the same data.

## By legal-set size

Cells are top-1 agreement / cross-entropy.

{breakdown('by_legal_size', 'Legal actions')}

{size_intervals}

## By phase

{breakdown('by_phase', 'Phase')}

## Targets with their own label

The flat model can't tell apart legal actions that share a label (discard
bundles, Road Building pairs with the same first edge), and splits the label's
probability among them. This subset keeps the {unshared['positions']:,} held-out rows
whose target action has a label to itself.

{unshared_results}

## Train, validation and held-out

{split_metrics}

Train to held-out cross-entropy: {gaps}.

## Training seeds

{seeds}

## Flat model sensitivity

The headline fits tune only the hidden width. These refits of the flat model
were added to the pipeline after the pilot's first held-out run, to check whether
its optimizer settings explain the gap. They use validation games only and change nothing above.

{sensitivity}

The lowest validation label cross-entropy among them is {best_refit:.3f}, against
{scorer_validation:.3f} for the scorer on the same rows. This grid is small, so
it doesn't bound what a better-regularized flat model could reach.

## Models

- **Legal-action scorer.** A shared network scores components of legal actions:
  {inputs['context']} context inputs (the T4.3 observation encoder, schema
  {versions['observation_features']}, plus public hands, bank, dev cards, pieces
  and awards) and {inputs['component']} component inputs (action type, the touched
  node, edge or hex, the resulting hand and payload). Action feature version
  {versions['action_features']}, action encoding version {versions['action_encoding']}.
  {models['scorer']['parameters']:,} parameters.
- **Flat spatial MLP.** {inputs['flat']:,} inputs (all nodes, edges and hexes in ID
  order plus the same context) and one logit per label, action label version
  {versions['action_labels']}, with illegal labels masked.
  {models['flat']['parameters']:,} parameters.
- **Action-type prior.** Each legal type is weighted by the share of training
  target weight it got when legal, and its actions share that weight. Rates: {prior}.
- **Uniform.** One over the legal-set size. The MCTS bot's heuristic priors
  need a simulator state and are uniform outside setup and robber moves, so
  they aren't used as a baseline.

Both networks have two ReLU layers and use AdamW (learning rate
{settings['learning_rate']}, weight decay {settings['weight_decay']}, batch
{settings['batch_size']}), at most {settings['epochs']} epochs with early stopping after
{settings['patience']} epochs without a lower validation loss. The scorer trains on
canonical cross-entropy and the flat model on label cross-entropy. {symmetry}
Width was chosen per model on validation with seed {settings['seeds'][0]}:

{search}

### Compound actions

- **Road Building.** A two-road action's logit is the sum of two component
  scores. The second is encoded with the first road already placed. The engine
  lists both orders of a pair as separate actions, and so does the softmax.
- **Discards.** A bundle's logit is the sum over resources of a score for
  "discard k of this resource". An exact recursion over resources gives the
  normalizer and the best bundle, so training and inference never expand the
  bundles into features (a 95-card hand has over 90,000). A component sees the
  whole hand but not how many cards of other resources the same bundle drops.
  The T4.1 shards still store each row's full legal list, and the loader checks
  that it names each legal bundle exactly once.
- **Other actions** (Year of Plenty pairs, trades, Knight with its target) have
  small legal sets and are scored as single components.

## Data

{targets['data']}

{data}

Forced decisions (one legal action) are excluded everywhere. {strides}
Training and validation seeds are outside both arena suites. Held-out games use
arena `heldout` seeds that the T4.3 report left unused. Rules {versions['rules']},
observation {versions['observation']}, training data {versions['training_data']}.

{type_table}

## Limits

{targets['limits']}
- Held-out seeds {splits['eval']['first_seed']}–{splits['eval']['last_seed']} are scored by this run. Held-out seeds
  {smoke[0]}–{smoke[-1]} were also used by a smoke run of this pipeline. T4.6 should
  evaluate from seed {next_seed} onward and skip those {len(smoke)}.{reused}
- Symmetry augmentation wasn't tried. The flat model learns each board position
  separately, so it may gain more from augmentation or far more games than the
  scorer would. That explanation of the gap is untested.
- This pilot is small. Treat the ranking as a starting point for T4.6, which
  compares policies in play at equal time.

## Reproduce

From the repo root with `.[training]` installed. Generation needs an empty
dataset directory.

```powershell
$env:PYTHONPATH = (Resolve-Path packages).Path
python -c "import catan_ml; print(catan_ml.__file__)"
{summary['command']}
```

The recorded run used Python {environment['python']}, PyTorch {environment['torch']}, NumPy
{environment['numpy']} and {environment['torch_threads']} torch thread on CPU: {timings}.
Shards and checkpoints are local artifacts under `data/`, which is not committed.
"""


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m catan_ml.policy_report SUMMARY.json REPORT.md")
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    summary = json.loads(source.read_text(encoding="utf-8"))
    target.write_text(render_report(summary, summary_name=source.name), encoding="utf-8")


if __name__ == "__main__":
    main()
