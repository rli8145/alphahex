"""Train the legal-action scorer and the flat policy, and report held-out agreement (T4.4).

Hidden width is chosen per model on the validation split. The held-out split is
only scored, never used for a choice. Neither checkpoint is served.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from catan_bots.value_network import ACTION_LABEL_VERSION, POLICY_NAMES
from catan_engine.observation import OBSERVATION_VERSION
from catan_engine.state import RULES_VERSION
from catan_eval.arena import SUITES

from .action_features import COMPONENT_NAMES, CONTEXT_NAMES
from .dataset import TrainingDataset, shard_set_digest
from .observation_features import FEATURE_SCHEMA_VERSION as OBSERVATION_FEATURE_VERSION
from .policy_checkpoint import ACTION_ENCODING_VERSION, ACTION_FEATURE_VERSION, FLAT_FEATURE_VERSION
from .policy_games import (
    FIRST_UNUSED_HELDOUT_SEED,
    GENERATION_FILE,
    GENERATION_VERSION,
    PILOT_LAST_HELDOUT_SEED,
    POLICY_SUITE_SPLITS,
    SMOKE_HELDOUT_SEEDS,
    TEACHER_VERSION,
    FairGreedyTeacher,
    generate_policy_games,
)
from .policy_metrics import (
    fit_type_prior,
    flat_rows,
    paired_differences,
    scorer_rows,
    summarize,
    type_prior_rows,
    uniform_rows,
)
from .policy_model import fit_policy, load_policy_model, save_policy_model
from .policy_report import SUMMARY_VERSION, render_report
from .policy_samples import PolicySample, flat_feature_schema, policy_sample
from .schema import TRAINING_DATA_VERSION
from .symmetry import augment_records

MODEL_KINDS = ("scorer", "flat")
_SPLITS = ("train", "val", "eval")
_BOOTSTRAP_SAMPLES = 1000
_ROWS = {"scorer": scorer_rows, "flat": flat_rows}
_SOURCE_FIELDS = ("teacher_type", "teacher_observation", "agent_spec", "agent_digest")
# (learning rate, weight decay) refits of the flat model, scored on validation only.
_FLAT_SENSITIVITY = (
    (0.003, 0.01), (0.003, 0.1), (0.003, 1.0), (0.001, 1e-4), (0.001, 0.1), (0.0003, 0.01), (0.0003, 0.1),
)


def read_policy_splits(
    dataset: TrainingDataset, *, symmetry: bool = False,
) -> tuple[dict[str, list[PolicySample]], dict, str]:
    """Read each split with the dataset's grouped assignment and encode it.

    Refuses rejected rows, privileged or missing policy teachers, training or
    validation games on arena seeds, evaluation games outside the unused
    held-out seeds, and any seed shared between splits. ``symmetry`` expands the
    training split only to its 12 board views. Each split's ``provenance`` counts
    its samples by the source of their targets. The third value is the digest of
    the shard bytes the samples were read from. A shard whose bytes differ between
    the split reads is refused.
    """
    encoded: dict[str, list[PolicySample]] = {}
    stats: dict[str, dict] = {}
    shard_digests: dict[str, str] = {}
    seen_seeds: dict[tuple[str, int], str] = {}
    arena = {seed for seeds in SUITES.values() for seed in seeds}
    for split in _SPLITS:
        loaded = dataset.read(split=split, suite_splits=POLICY_SUITE_SPLITS)
        for name, digest in loaded.shard_digests.items():
            # Each split is a separate read, so a shard rewritten in between would mix two datasets.
            if shard_digests.setdefault(name, digest) != digest:
                raise ValueError(f"shard {name} changed while the splits were being read")
        if loaded.rejected_headers or loaded.rejected_rows or loaded.missing_rows:
            raise ValueError(
                f"dataset has {loaded.rejected_headers} rejected headers, {loaded.rejected_rows} rejected rows "
                f"and {loaded.missing_rows} missing rows. Check {dataset.root / 'quarantine'}"
            )
        records = sorted(loaded.records, key=lambda row: (row["game"]["game_id"], row["ply"]))
        for record in records:
            seeds = record["game"]["seeds"]
            for kind, value in seeds.items():
                if seen_seeds.setdefault((kind, value), split) != split:
                    raise ValueError(f"{kind} {value} appears in more than one split")
            seed = seeds["runner_seed"]
            if split != "eval" and seed in arena:
                raise ValueError(f"{split} game runner_seed {seed} is in an arena seed suite")
            if split == "eval" and (seed not in SUITES["heldout"] or seed < FIRST_UNUSED_HELDOUT_SEED):
                raise ValueError(f"eval game runner_seed {seed} is not an unused arena heldout seed")
        augmented = augment_records(records, symmetry=symmetry and split == "train")
        samples, sources = [], Counter()
        for record in augmented:
            if (sample := policy_sample(record)) is not None:
                samples.append(sample)
                sources[tuple(record["provenance"][field] for field in _SOURCE_FIELDS)] += 1
        if not samples:
            raise ValueError(f"the {split} split has no policy targets")
        encoded[split] = samples
        sizes = np.asarray([sample.size for sample in samples])
        stats[split] = {
            "games": len({record["game"]["game_id"] for record in records}),
            "first_seed": min(record["game"]["seeds"]["runner_seed"] for record in records),
            "last_seed": max(record["game"]["seeds"]["runner_seed"] for record in records),
            "rows": len(records),
            "samples": len(samples),
            "provenance": [
                {**dict(zip(_SOURCE_FIELDS, source, strict=True)), "samples": count}
                for source, count in sorted(sources.items(), key=lambda item: tuple(map(str, item[0])))
            ],
            "teacher_types": dict(sorted(Counter(r["provenance"]["teacher_type"] for r in records).items())),
            "teacher_observation": dict(sorted(
                Counter(r["provenance"]["teacher_observation"] for r in records).items()
            )),
            "target_action_types": dict(sorted(Counter(sample.target_type for sample in samples).items())),
            "legal_size": {
                "mean": float(sizes.mean()), "median": float(np.median(sizes)), "max": int(sizes.max()),
            },
            # Rows whose target action shares its label with another legal action.
            "targets_sharing_a_label": sum(_shares_label(sample) for sample in samples),
        }
    return encoded, stats, shard_set_digest(shard_digests)


def _matching_generation(root: Path, shards_digest: str) -> dict | None:
    """The generator's summary, only if it wrote exactly the shards that were loaded.

    ``shards_digest`` comes from the bytes read, so a directory that changes
    afterwards can't lend its summary to the samples.
    """
    path = root / GENERATION_FILE
    if not path.exists():
        return None
    generation = json.loads(path.read_text(encoding="utf-8"))
    if generation.get("version") != GENERATION_VERSION or generation.get("shards_digest") != shards_digest:
        return None
    return generation


def _shares_label(sample: PolicySample) -> bool:
    if sample.discard is not None:
        return sample.size > 1
    label = sample.labels[int(sample.target.argmax())]
    return bool((sample.labels == label).sum() > 1)


def run_policy_baseline(
    dataset: TrainingDataset,
    *,
    output_dir: Path,
    seeds: Sequence[int] = (0, 1, 2),
    hidden_sizes: Sequence[int] = (32, 64, 128),
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 0.003,
    weight_decay: float = 1e-4,
    patience: int = 5,
    symmetry: bool = False,
    command: str | None = None,
) -> dict:
    """Fit both models, score them and the trivial baselines, and save checkpoints."""
    if not seeds or not hidden_sizes:
        raise ValueError("at least one seed and one hidden size are required")
    started = perf_counter()
    samples, splits, shards_digest = read_policy_splits(dataset, symmetry=symmetry)
    timings = {"read_and_encode_s": perf_counter() - started}
    settings = {
        "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "weight_decay": weight_decay, "patience": patience,
    }
    rows: dict[str, dict[str, np.ndarray]] = {}
    models, seed_runs = {}, {}
    for kind in MODEL_KINDS:
        started = perf_counter()
        search = []
        for hidden_size in hidden_sizes:
            model, history = fit_policy(
                kind, samples["train"], samples["val"], seed=seeds[0], hidden_size=hidden_size, **settings,
            )
            best = min(history, key=lambda entry: entry["validation_loss"])
            search.append({"hidden_size": hidden_size, "epochs_run": len(history), "best": best})
            print(f"{kind} hidden {hidden_size}: val loss {best['validation_loss']:.4f} "
                  f"at epoch {best['epoch']}/{len(history)}", flush=True)
            if best["validation_loss"] == min(entry["best"]["validation_loss"] for entry in search):
                chosen, chosen_history = model, history
        rows[kind] = {split: _ROWS[kind](chosen, samples[split]) for split in _SPLITS}
        runs = [{"seed": seeds[0], "eval": _means(rows[kind]["eval"])}]
        for seed in seeds[1:]:
            model, history = fit_policy(
                kind, samples["train"], samples["val"], seed=seed, hidden_size=chosen.hidden_size, **settings,
            )
            runs.append({"seed": seed, "eval": _means(_ROWS[kind](model, samples["eval"]))})
            print(f"{kind} seed {seed}: {len(history)} epochs", flush=True)
        seed_runs[kind] = runs

        path = save_policy_model(
            output_dir / f"t44-policy-{kind}.json", chosen,
            training={"task": "T4.4", "seed": seeds[0], "symmetry": symmetry, **settings},
        )
        reloaded, metadata = load_policy_model(path, kind)
        if not np.array_equal(_ROWS[kind](reloaded, samples["eval"]), rows[kind]["eval"]):
            raise RuntimeError(f"the reloaded {kind} checkpoint scores differently")
        models[kind] = {
            "hidden_size": chosen.hidden_size,
            "parameters": sum(parameter.numel() for parameter in chosen.parameters()),
            "inputs": chosen.first.in_features,
            "best_epoch": min(chosen_history, key=lambda entry: entry["validation_loss"])["epoch"],
            "history": chosen_history,
            "hidden_search": search,
            "weights_digest": metadata["weights_digest"],
        }
        timings[f"{kind}_fit_and_score_s"] = perf_counter() - started

    # Check that the flat comparison isn't an artifact of its optimizer settings.
    # Nothing here changes the models above or touches the held-out split.
    started = perf_counter()
    sensitivity = []
    for rate, decay in _FLAT_SENSITIVITY:
        model, history = fit_policy(
            "flat", samples["train"], samples["val"], seed=seeds[0], hidden_size=models["flat"]["hidden_size"],
            **{**settings, "learning_rate": rate, "weight_decay": decay},
        )
        scored = _ROWS["flat"](model, samples["val"])
        best = min(history, key=lambda entry: entry["validation_loss"])
        sensitivity.append({
            "learning_rate": rate, "weight_decay": decay, "best_epoch": best["epoch"], "epochs_run": len(history),
            "validation_top1": float(scored[:, 0].mean()),
            "validation_label_cross_entropy": float(scored[:, 3].mean()),
        })
        print(f"flat lr {rate} decay {decay}: val loss {best['validation_loss']:.4f}", flush=True)
    timings["flat_sensitivity_s"] = perf_counter() - started

    prior = fit_type_prior(samples["train"])
    rows["uniform"] = {split: uniform_rows(samples[split]) for split in _SPLITS}
    rows["type_prior"] = {split: type_prior_rows(prior, samples[split]) for split in _SPLITS}
    metrics = {
        split: {
            name: summarize(by_split[split], samples[split], seed=seeds[0], bootstrap_samples=_BOOTSTRAP_SAMPLES)
            for name, by_split in rows.items()
        }
        for split in _SPLITS
    }
    differences = {
        f"{name}_minus_{reference}": paired_differences(
            rows[name]["eval"], rows[reference]["eval"], samples["eval"],
            seed=seeds[0], bootstrap_samples=_BOOTSTRAP_SAMPLES,
        )
        for name, reference in (("scorer", "flat"), ("scorer", "type_prior"), ("flat", "type_prior"))
    }
    unshared = _unshared_label_metrics(rows, samples["eval"], seed=seeds[0])
    identity = FairGreedyTeacher().describe()
    # What the report may describe as the pilot teacher, if the rows match it.
    teacher = {
        "agent_spec": identity["spec"], "agent_digest": identity["model_digest"], "version": TEACHER_VERSION,
    }
    generation = _matching_generation(dataset.root, shards_digest)
    return {
        "version": SUMMARY_VERSION,
        "task": "T4.4",
        "versions": {
            "rules": RULES_VERSION,
            "observation": OBSERVATION_VERSION,
            "training_data": TRAINING_DATA_VERSION,
            "observation_features": OBSERVATION_FEATURE_VERSION,
            "action_features": ACTION_FEATURE_VERSION,
            "action_encoding": ACTION_ENCODING_VERSION,
            "flat_features": FLAT_FEATURE_VERSION,
            "action_labels": ACTION_LABEL_VERSION,
        },
        "pilot_teacher": teacher,
        "used_heldout_seeds": {"pilot_last": PILOT_LAST_HELDOUT_SEED, "smoke_run": list(SMOKE_HELDOUT_SEEDS)},
        "inputs": {
            "context": len(CONTEXT_NAMES), "component": len(COMPONENT_NAMES),
            "flat": len(flat_feature_schema()["names"]), "labels": len(POLICY_NAMES),
        },
        "settings": {**settings, "seeds": list(seeds), "hidden_sizes": list(hidden_sizes), "symmetry": symmetry},
        "bootstrap_samples": _BOOTSTRAP_SAMPLES,
        "generation": generation,
        "splits": splits,
        "type_prior": prior,
        "models": models,
        "metrics": metrics,
        "paired_differences": differences,
        "unshared_label_eval": unshared,
        "seed_runs": seed_runs,
        "flat_sensitivity": sensitivity,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "timings_s": timings,
        "command": command,
    }


def _unshared_label_metrics(
    rows: dict[str, dict[str, np.ndarray]], held_out: list[PolicySample], *, seed: int,
) -> dict:
    """Score the rows where the flat head can name the target exactly.

    There may be none, for example when every held-out row is a discard.
    """
    exact = np.flatnonzero([not _shares_label(sample) for sample in held_out])
    if not len(exact):
        return {"positions": 0}
    chosen = [held_out[index] for index in exact]
    return {
        "positions": len(exact),
        "metrics": {
            name: summarize(by_split["eval"][exact], chosen, seed=seed, bootstrap_samples=_BOOTSTRAP_SAMPLES)
            for name, by_split in rows.items()
        },
        "scorer_minus_flat": paired_differences(
            rows["scorer"]["eval"][exact], rows["flat"]["eval"][exact], chosen,
            seed=seed, bootstrap_samples=_BOOTSTRAP_SAMPLES,
        ),
    }


def _means(rows: np.ndarray) -> dict[str, float]:
    return {"top1": float(rows[:, 0].mean()), "cross_entropy": float(rows[:, 1].mean())}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="directory of T4.1 game shards")
    parser.add_argument("--generate", action="store_true", help="generate the fair-greedy pilot first")
    parser.add_argument("--workers", type=int, default=1, help="processes for --generate")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory for the offline checkpoints")
    parser.add_argument("--summary", type=Path, required=True, help="output metrics JSON")
    parser.add_argument("--report", type=Path, required=True, help="output Markdown report")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="the first is the primary run")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--symmetry", action="store_true", help="expand the training split with the 12 symmetries")
    args = parser.parse_args(argv)
    if args.summary.resolve() == args.report.resolve():
        parser.error("--summary and --report need distinct paths")
    torch.set_num_threads(1)
    arguments = list(sys.argv[1:] if argv is None else argv)
    command = " ".join(["python -m catan_ml.policy_baseline", *arguments]).replace("\\", "/")
    print(f"catan_ml: {Path(__file__).resolve().parent / '__init__.py'}", flush=True)
    dataset = TrainingDataset(args.dataset)
    generation_s = None
    if args.generate:
        started = perf_counter()
        print(json.dumps(generate_policy_games(dataset, workers=args.workers), indent=2), flush=True)
        generation_s = perf_counter() - started
    summary = run_policy_baseline(
        dataset, output_dir=args.output_dir, seeds=args.seeds, hidden_sizes=args.hidden_sizes,
        epochs=args.epochs, symmetry=args.symmetry, command=command,
    )
    if generation_s is not None:
        summary["timings_s"] = {"generate_s": generation_s, **summary["timings_s"]}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(summary, summary_name=args.summary.name), encoding="utf-8")


if __name__ == "__main__":
    main()
