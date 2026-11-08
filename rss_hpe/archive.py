"""Versioned evaluation archive / cache of ``(case, configuration, solver seed)`` RSS runs.

One JSON line per completed run. The cache key identifies the run completely (design 15.5)::

    key = sha256(observer content hash | canonical ACTIVE configuration | solver seed | RSS implementation commit |
                 loss-scale id | source-prior identity | dtype | budget)

so a lucky seed is never silently substituted on revisit and a changed code version, prior or budget never reuses a
stale result. Only the parent process appends; lines are flushed and fsynced in batches, and a truncated final line
from an interrupted run is ignored on load (the run is simply recomputed).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

from rss_hpe.records import canonical_json, sha256_hex

ARCHIVE_VERSION = 1


def run_key(
    content_hash: str,
    config_canonical: dict[str, Any],
    solver_seed: int,
    *,
    code_id: str,
    scales_id: str,
    prior_id: str,
    budget: int,
    dtype: str = "float64",
    reward_id: str = "",
) -> str:
    return sha256_hex(
        content_hash,
        canonical_json(config_canonical),
        str(int(solver_seed)),
        code_id,
        scales_id,
        prior_id,
        dtype,
        str(int(budget)),
        reward_id,
        str(ARCHIVE_VERSION),
    )


class Archive:
    def __init__(self, directory: str | Path, name: str = "records.jsonl", *, fsync_every: int = 64):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / name
        self.fsync_every = int(fsync_every)
        self._rows: dict[str, dict[str, Any]] = {}
        self._handle = None
        self._pending = 0
        self.load()

    # ---- reading -----------------------------------------------------------------------------------------------------
    def load(self) -> None:
        self._rows = {}
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated final line of an interrupted run
                if "key" in row:
                    self._rows[row["key"]] = row

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, key: str) -> bool:
        return key in self._rows

    def get(self, key: str) -> dict[str, Any] | None:
        return self._rows.get(key)

    def rows(self) -> Iterator[dict[str, Any]]:
        return iter(self._rows.values())

    def select(self, **equals: Any) -> list[dict[str, Any]]:
        return [r for r in self._rows.values() if all(r.get(k) == v for k, v in equals.items())]

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(list(self._rows.values()))

    # ---- writing -----------------------------------------------------------------------------------------------------
    def add(self, row: dict[str, Any]) -> None:
        if "key" not in row:
            raise ValueError("archive rows need a 'key'")
        if row["key"] in self._rows:
            return
        if self._handle is None:
            self._handle = open(self.path, "a", encoding="utf-8")
        self._handle.write(json.dumps(row, sort_keys=True, default=_json_default, allow_nan=True) + "\n")
        self._rows[row["key"]] = row
        self._pending += 1
        if self._pending >= self.fsync_every:
            self.flush()

    def add_many(self, rows: Iterable[dict[str, Any]]) -> None:
        for row in rows:
            self.add(row)

    def flush(self) -> None:
        if self._handle is not None:
            self._handle.flush()
            os.fsync(self._handle.fileno())
        self._pending = 0

    def close(self) -> None:
        if self._handle is not None:
            self.flush()
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "Archive":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _json_default(value: Any) -> Any:
    import numpy as np

    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialise {type(value)!r}")
