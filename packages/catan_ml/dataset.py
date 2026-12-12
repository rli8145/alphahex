"""Atomic per-game JSONL storage and deterministic dataset reads."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from time import sleep, time, time_ns
from typing import Literal, TypeVar

from catan_eval.arena import SUITES

from ._validation import load_json, validate_game, validate_record, validate_shard
from .schema import TRAINING_DATA_VERSION, DatasetManifest, GameMetadata, GameShard, Split, TrainingRecord

DEFAULT_DATA_ROOT = Path("data/training")
_SPLITS = ("train", "val", "eval")
_HELDOUT_SEEDS = frozenset(
    seed
    for suite, seeds in SUITES.items() if suite.startswith("heldout")
    for seed in seeds
)
_ARENA_DEVELOPMENT_SUITE_BY_SEED = {
    seed: suite
    for suite, seeds in SUITES.items() if not suite.startswith("heldout")
    for seed in seeds
}
_TEMP_PREFIX = ".training-"
_STALE_TEMP_S = 3600.0
# Windows can refuse to open or replace a file while another handle holds it.
_RETRY_DELAYS_S = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64)
_T = TypeVar("_T")
_SeedKey = tuple[str, int]


def _retry_permission(operation: Callable[[], _T]) -> _T:
    for delay in _RETRY_DELAYS_S:
        try:
            return operation()
        except PermissionError:
            sleep(delay)
    return operation()


def _remove_stale_temps(directory: Path) -> None:
    """Delete temp files abandoned by killed writers. Recent ones may be in use."""
    cutoff = time() - _STALE_TEMP_S
    for path in directory.glob(f"{_TEMP_PREFIX}*.jsonl"):
        with suppress(OSError):
            if path.stat().st_mtime < cutoff:
                path.unlink()


def _json_line(value: object) -> bytes:
    return (json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _write_jsonl(path: Path, rows: Iterable[object]) -> None:
    temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=_TEMP_PREFIX, suffix=".jsonl", delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            for row in rows:
                temp.write(_json_line(row))
            temp.flush()
            os.fsync(temp.fileno())
        _retry_permission(lambda: os.replace(temp_path, path))
    finally:
        temp_path.unlink(missing_ok=True)


def _shard_name(game_id: str) -> str:
    digest = hashlib.sha256(game_id.encode("utf-8")).hexdigest()
    return f"game-{digest}.jsonl"


def shard_content_digest(data: bytes) -> str:
    """Identify one shard's content. The header's write time is left out."""
    first_line, _, rows = data.partition(b"\n")
    header = load_json(first_line)
    header.pop("written_at_ns", None)
    return hashlib.sha256(json.dumps(header, sort_keys=True).encode("utf-8") + b"\n" + rows).hexdigest()


def shard_set_digest(digests: Mapping[str, str]) -> str:
    """Identify a set of shards from each file name's content digest."""
    listing = "".join(f"{name} {digest};" for name, digest in sorted(digests.items()))
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()


def _read_header(raw: bytes, path: Path) -> GameShard:
    header = validate_shard(load_json(raw))
    if path.name != _shard_name(header["game"]["game_id"]):
        raise ValueError("game_id does not match shard filename")
    return header


def _read_first_line(path: Path) -> bytes:
    with path.open("rb") as stream:
        return stream.readline()


def _split_override(game: GameMetadata, suite_splits: Mapping[str, Split]) -> Split | None:
    suite = game["board_suite"]
    if suite.startswith("heldout") or game["seeds"]["runner_seed"] in _HELDOUT_SEEDS:
        return "eval"
    assignment = suite_splits.get(suite)
    if assignment is not None and assignment not in _SPLITS:
        raise ValueError(f"invalid split for board suite {suite!r}: {assignment!r}")
    return assignment


def _seed_key(game: GameMetadata) -> _SeedKey:
    return game["board_suite"], game["seeds"]["runner_seed"]


def _hash_split(seed_key: _SeedKey) -> Split:
    key = json.dumps(seed_key, separators=(",", ":"), ensure_ascii=True)
    bucket = int.from_bytes(hashlib.sha256(key.encode("ascii")).digest(), "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "eval"


def _validate_arena_split(seed: int, split: Split) -> Split:
    if split != "eval" and (suite := _ARENA_DEVELOPMENT_SUITE_BY_SEED.get(seed)) is not None:
        raise ValueError(f"{split} game runner_seed {seed} is in the arena {suite} seed suite")
    return split


def split_game(game: GameMetadata, *, suite_splits: Mapping[str, Split] | None = None) -> Split:
    """Assign a game in isolation using its suite override or seed key.

    Use ``TrainingDataset.read(split=...)`` for training and evaluation. It
    assigns each group using all indexed games linked by pair ID or seed key.
    """
    key = _seed_key(game)
    split = _split_override(game, suite_splits or {}) or _hash_split(key)
    return _validate_arena_split(key[1], split)


def _group_splits(games: Sequence[GameMetadata], suite_splits: Mapping[str, Split]) -> dict[_SeedKey, Split]:
    # Each seed key already represents all games that share that suite and seed.
    parents: dict[_SeedKey, _SeedKey] = {}
    pair_keys: dict[str, _SeedKey] = {}

    def root(key: _SeedKey) -> _SeedKey:
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for game in games:
        key = _seed_key(game)
        parents.setdefault(key, key)
        if (pair_id := game.get("pair_id")) is not None:
            smaller, larger = sorted((root(key), root(pair_keys.setdefault(pair_id, key))))
            parents[larger] = smaller

    overrides: dict[_SeedKey, Split] = {}
    for game in games:
        if (assignment := _split_override(game, suite_splits)) is not None:
            key = root(_seed_key(game))
            overrides[key] = max(overrides.get(key, "train"), assignment, key=_SPLITS.index)

    # Every union keeps the smallest seed key as the root. Ordinary groups
    # sharing one seed key retain their original hash assignment.
    groups = {key: overrides.get(key) or _hash_split(key) for key, parent in parents.items() if key == parent}
    return {key: _validate_arena_split(key[1], groups[root(key)]) for key in parents}


@dataclass(frozen=True)
class DatasetRead:
    """Validated rows plus diagnostics for the requested read.

    Rejected rows count physical data lines, including ones under an unreadable
    header. Missing rows and unreadable headers are counted separately.
    ``quarantine_paths`` holds one report per bad shard. It omits a report that
    could not be written, for example under a read-only root.
    ``shard_digests`` maps each shard with a readable header that was read to the
    content digest of the exact bytes the records came from.
    """

    records: tuple[TrainingRecord, ...]
    rejected_rows: int
    missing_rows: int
    rejected_headers: int
    quarantine_paths: tuple[Path, ...]
    shard_digests: Mapping[str, str] = field(default_factory=dict)


class TrainingDataset:
    """Read and publish whole-game shards under a dataset directory.

    Each game ID names one shard. Retrying a write replaces that game in one
    rename, while an interrupted write leaves the previous shard readable.
    """

    def __init__(self, root: str | Path = DEFAULT_DATA_ROOT) -> None:
        self.root = Path(root)

    def append_game(
        self,
        game: GameMetadata,
        records: Sequence[TrainingRecord],
        *,
        winner: Literal[0, 1] | None,
        truncated: bool,
    ) -> Path:
        """Publish a whole game after validating every row. Return its shard path.

        ``winner`` and ``truncated`` come from the runner result. Every row's
        value target must agree with them. Symmetry-augmented training rows
        are rejected. Publish both members of each pair before consumers read
        the dataset for training or evaluation.
        """
        validate_game(game)
        self.root.mkdir(parents=True, exist_ok=True)
        _remove_stale_temps(self.root)
        _remove_stale_temps(self.root / "quarantine")
        path = self.root / _shard_name(game["game_id"])
        records = tuple(records)
        header: GameShard = {
            "version": TRAINING_DATA_VERSION,
            "game": game,
            "written_at_ns": time_ns(),
            "record_count": len(records),
            "winner": winner,
            "truncated": truncated,
        }
        validate_shard(header)

        def rows() -> Iterable[GameShard | TrainingRecord]:
            yield header
            previous = -1
            for record in records:
                row = validate_record(record, header, after_ply=previous)
                yield row
                previous = row["ply"]

        _write_jsonl(path, rows())
        return path

    def _index(self) -> tuple[list[tuple[Path, GameShard]], list[tuple[Path, str]]]:
        entries = []
        invalid = []
        for path in sorted(self.root.glob("game-*.jsonl")):
            # Close the file before validating so a writer can replace it.
            raw = _retry_permission(lambda: _read_first_line(path))
            try:
                entries.append((path, _read_header(raw, path)))
            except (ValueError, RecursionError) as exc:
                invalid.append((path, str(exc)))
        entries.sort(key=lambda entry: (entry[1]["written_at_ns"], entry[1]["game"]["game_id"]))
        return entries, invalid

    def manifest(self) -> DatasetManifest:
        """Return the game index. Use read() to quarantine invalid shards."""
        entries, invalid = self._index()
        if invalid:
            path, reason = invalid[0]
            raise ValueError(f"invalid shard header in {path.name}: {reason}")
        return {"version": TRAINING_DATA_VERSION, "games": [header for _, header in entries]}

    def read(
        self,
        *,
        recent_games: int | None = None,
        split: Split | None = None,
        suite_splits: Mapping[str, Split] | None = None,
    ) -> DatasetRead:
        """Read the last N games by publication order, optionally filtering by split.

        This is the authoritative split assignment. All valid indexed headers
        are grouped by shared pair IDs and suite/seed keys before applying
        the recent-game limit. Adding a missing partner or restoring an invalid
        header can change the assignment of its group. Split-aware reads reject
        training or validation assignments on arena development seeds.

        Invalid rows are reported under ``quarantine/`` with source, line,
        reason and the original line. A report is named by a hash of the shard's
        name and contents, so repeated reads reuse it. Headers that cannot be
        indexed are quarantined along with their rows because their game scope
        is unknown. Shards stay in place and are counted on every read.
        """
        if recent_games is not None and (type(recent_games) is not int or recent_games < 0):
            raise ValueError("recent_games must be a nonnegative integer")
        if split is not None and split not in _SPLITS:
            raise ValueError(f"invalid split: {split!r}")
        entries, invalid = self._index()
        assignments = _group_splits([header["game"] for _, header in entries], suite_splits or {}) if split else {}
        if recent_games is not None:
            entries = entries[max(0, len(entries) - recent_games):]

        indexed_games = {}
        for path, header in entries:
            game = header["game"]
            if split is not None and assignments[_seed_key(game)] != split:
                continue
            indexed_games[path] = game
        paths = list(indexed_games)
        paths.extend(path for path, _ in invalid)
        records: list[TrainingRecord] = []
        shard_digests: dict[str, str] = {}
        quarantine: list[dict] = []
        quarantine_paths: list[Path] = []
        rejected_rows = missing_rows = rejected_headers = 0

        def reject(path: Path, line: int, reason: str, raw: bytes | None) -> None:
            quarantine.append({
                "version": TRAINING_DATA_VERSION,
                "shard": path.name,
                "line": line,
                "reason": reason,
                "raw": raw.decode("utf-8", errors="surrogateescape") if raw is not None else None,
            })

        for path in paths:
            # Take a snapshot and release the file before the slower validation.
            data = _retry_permission(path.read_bytes)
            stream = io.BytesIO(data)
            quarantine.clear()
            raw_header = stream.readline()
            try:
                header = _read_header(raw_header, path)
            except (ValueError, RecursionError) as exc:
                rejected_headers += 1
                reject(path, 1, str(exc), raw_header)
                for line, raw in enumerate(stream, start=2):
                    rejected_rows += 1
                    reject(path, line, "unreadable shard header", raw)
            else:
                # A writer may have changed the game's split metadata since indexing.
                if split is not None and header["game"] != indexed_games.get(path):
                    continue
                shard_digests[path.name] = shard_content_digest(data)

                previous = -1
                line = 1
                for line, raw in enumerate(stream, start=2):
                    try:
                        if line - 1 > header["record_count"]:
                            raise ValueError("row exceeds shard record_count")
                        record = validate_record(load_json(raw), header, after_ply=previous)
                    except (ValueError, RecursionError) as exc:
                        rejected_rows += 1
                        reject(path, line, str(exc), raw)
                    else:
                        records.append(record)
                        previous = record["ply"]
                missing = header["record_count"] - (line - 1)
                if missing > 0:
                    missing_rows += missing
                    reject(path, line + 1, f"shard is missing {missing} of {header['record_count']} declared rows", None)

            if quarantine and (report := self._quarantine(path, data, quarantine)) is not None:
                quarantine_paths.append(report)

        return DatasetRead(
            tuple(records), rejected_rows, missing_rows, rejected_headers, tuple(quarantine_paths), shard_digests,
        )

    def _quarantine(self, shard: Path, data: bytes, rows: list[dict]) -> Path | None:
        """Write a shard's report once. Return None if it cannot be written."""
        digest = hashlib.sha256(shard.name.encode("utf-8") + b"\0" + data).hexdigest()
        report = self.root / "quarantine" / f"{digest}.jsonl"
        try:
            if not report.exists():
                report.parent.mkdir(exist_ok=True)
                _write_jsonl(report, rows)
        except OSError:
            return None
        return report
