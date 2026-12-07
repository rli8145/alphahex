"""Atomic per-game JSONL storage and deterministic dataset reads."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import time_ns
from uuid import uuid4

from ._validation import load_json, validate_game, validate_record, validate_shard
from .schema import TRAINING_DATA_VERSION, DatasetManifest, GameMetadata, GameShard, Split, TrainingRecord

DEFAULT_DATA_ROOT = Path("data/training")
_SPLITS = ("train", "val", "eval")


def _json_line(value: object) -> bytes:
    return (json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _write_jsonl(path: Path, rows: Iterable[object]) -> None:
    temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".training-", suffix=".jsonl", delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            for row in rows:
                temp.write(_json_line(row))
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _shard_name(game_id: str) -> str:
    digest = hashlib.sha256(game_id.encode("utf-8")).hexdigest()
    return f"game-{digest}.jsonl"


def _read_header(raw: bytes, path: Path) -> GameShard:
    header = validate_shard(load_json(raw))
    if path.name != _shard_name(header["game"]["game_id"]):
        raise ValueError("game_id does not match shard filename")
    return header


def split_game(game: GameMetadata, *, suite_splits: Mapping[str, Split] | None = None) -> Split:
    """Assign a whole game to a split. The heldout board suite defaults to eval.

    ``suite_splits`` can pin a named suite to a split. Remaining suites get
    80/10/10 buckets from SHA-256 of the compact JSON pair [suite, game_id].
    Use a pinned suite for boards held out from training across many games.
    """
    suite = game["board_suite"]
    assignment = (suite_splits or {}).get(suite, "eval" if suite == "heldout" else None)
    if assignment is not None:
        if assignment not in _SPLITS:
            raise ValueError(f"invalid split for board suite {suite!r}: {assignment!r}")
        return assignment
    key = json.dumps([suite, game["game_id"]], separators=(",", ":"), ensure_ascii=True)
    bucket = int.from_bytes(hashlib.sha256(key.encode("ascii")).digest(), "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "eval"


@dataclass(frozen=True)
class DatasetRead:
    """Validated rows plus diagnostics for the requested read.

    Rejected rows count physical data lines, including ones under an unreadable
    header. Missing rows and unreadable headers are counted separately.
    """

    records: tuple[TrainingRecord, ...]
    rejected_rows: int
    missing_rows: int
    rejected_headers: int
    quarantine_path: Path | None


class TrainingDataset:
    """Read and publish whole-game shards under a dataset directory.

    Each game ID names one shard. Retrying a write replaces that game in one
    rename, while an interrupted write leaves the previous shard readable.
    """

    def __init__(self, root: str | Path = DEFAULT_DATA_ROOT) -> None:
        self.root = Path(root)

    def append_game(self, game: GameMetadata, records: Sequence[TrainingRecord]) -> Path:
        """Publish a whole game after validating every row. Return its shard path."""
        validate_game(game)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / _shard_name(game["game_id"])
        records = tuple(records)
        header: GameShard = {
            "version": TRAINING_DATA_VERSION,
            "game": game,
            "written_at_ns": time_ns(),
            "record_count": len(records),
        }

        def rows() -> Iterable[GameShard | TrainingRecord]:
            yield header
            previous = -1
            for record in records:
                row = validate_record(record, game, after_ply=previous)
                yield row
                previous = row["ply"]

        _write_jsonl(path, rows())
        return path

    def _index(self) -> tuple[list[tuple[Path, GameShard]], list[tuple[Path, str]]]:
        entries = []
        invalid = []
        for path in sorted(self.root.glob("game-*.jsonl")):
            with path.open("rb") as stream:
                try:
                    entries.append((path, _read_header(stream.readline(), path)))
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

        Invalid rows are written to a new quarantine report with source, line,
        reason and the original line. Headers that cannot be indexed are
        quarantined along with their rows because their game scope is unknown.
        """
        if recent_games is not None and (type(recent_games) is not int or recent_games < 0):
            raise ValueError("recent_games must be a nonnegative integer")
        if split is not None and split not in _SPLITS:
            raise ValueError(f"invalid split: {split!r}")
        entries, invalid = self._index()
        if recent_games is not None:
            entries = entries[max(0, len(entries) - recent_games):]

        paths = [
            path for path, header in entries
            if split is None or split_game(header["game"], suite_splits=suite_splits) == split
        ]
        paths.extend(path for path, _ in invalid)
        records: list[TrainingRecord] = []
        quarantine: list[dict] = []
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
            with path.open("rb") as stream:
                raw_header = stream.readline()
                try:
                    header = _read_header(raw_header, path)
                except (ValueError, RecursionError) as exc:
                    rejected_headers += 1
                    reject(path, 1, str(exc), raw_header)
                    for line, raw in enumerate(stream, start=2):
                        rejected_rows += 1
                        reject(path, line, "unreadable shard header", raw)
                    continue
                if split is not None and split_game(header["game"], suite_splits=suite_splits) != split:
                    continue

                previous = -1
                line = 1
                for line, raw in enumerate(stream, start=2):
                    try:
                        if line - 1 > header["record_count"]:
                            raise ValueError("row exceeds shard record_count")
                        record = validate_record(load_json(raw), header["game"], after_ply=previous)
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

        quarantine_path = None
        if quarantine:
            quarantine_path = self.root / f"quarantine-{uuid4().hex}.jsonl"
            _write_jsonl(quarantine_path, quarantine)
        return DatasetRead(tuple(records), rejected_rows, missing_rows, rejected_headers, quarantine_path)
