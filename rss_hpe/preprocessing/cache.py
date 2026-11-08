"""Preprocessing cache that never makes preprocessing look free.

Preprocessing is done once per candidate configuration, not once per RSS matrix evaluation. A cache hit returns the
stored arrays, but every outcome still carries the *logical* cost (what the computation took when it was first
computed) next to the *actual* seconds spent on this call, so runtime comparisons between configurations stay fair.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import copy
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from rss_hpe.records import canonical_json, sha256_hex

# Bump whenever any preprocessing algorithm (bias correction, MSSA, legacy adapter, normalisation) changes behaviour.
PREPROCESS_VERSION = "rss_hpe.preprocess/1"


def json_safe(value: Any) -> Any:
    """Recursively convert numpy types to Python ones and non-finite floats to ``None`` (JSON-clean, deterministic)."""

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


@dataclass(frozen=True)
class CachedPreprocess:
    """What a computation produces: the preprocessed quaternions, diagnostics and its measured (logical) cost."""

    q: np.ndarray
    info: dict[str, Any]
    logical_cost: dict[str, float]  # seconds_bias, seconds_ssa, seconds_total of the original computation


@dataclass(frozen=True)
class CacheOutcome:
    q: np.ndarray
    info: dict[str, Any]
    logical_cost: dict[str, float]
    actual_seconds: float  # wall time of this call: ~0 on a hit, the computation (+ store) on a miss
    cache_hit: bool


def make_key(
    observer_hash: str,
    bias_mode: str,
    implementation: str | None,
    window: int | None,
    rank: int | None,
    dtype: str = "float64",
    version: str = PREPROCESS_VERSION,
) -> str:
    """Cache key over ``(observer content hash, bias mode, SSA implementation, version, window, rank, dtype)``."""

    return sha256_hex(
        canonical_json(
            {
                "observer": observer_hash,
                "bias_mode": bias_mode,
                "implementation": "none" if implementation is None else implementation,
                "version": version,
                "window": None if window is None else int(window),
                "rank": None if rank is None else int(rank),
                "dtype": str(np.dtype(dtype)),
            }
        )
    )


class PreprocessCache:
    """In-memory LRU cache with an optional on-disk ``.npz`` directory (single process; guarded by a lock)."""

    def __init__(self, max_entries: int = 128, directory: str | os.PathLike[str] | None = None) -> None:
        if int(max_entries) < 1:
            raise ValueError("max_entries must be >= 1.")
        self.max_entries = int(max_entries)
        self.directory = None if directory is None else Path(directory)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
        self._entries: OrderedDict[str, CachedPreprocess] = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    make_key = staticmethod(make_key)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._entries or (self.directory is not None and self._path(key).exists())

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = self.misses = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "size": len(self._entries)}

    # ----- storage -----------------------------------------------------------------------------------------------
    def _path(self, key: str) -> Path:
        assert self.directory is not None
        return self.directory / f"{key}.npz"

    def _remember(self, key: str, entry: CachedPreprocess) -> None:
        frozen_q = np.array(entry.q, copy=True)
        frozen_q.setflags(write=False)
        self._entries[key] = CachedPreprocess(frozen_q, copy.deepcopy(entry.info), dict(entry.logical_cost))
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def _load_disk(self, key: str) -> CachedPreprocess | None:
        if self.directory is None:
            return None
        path = self._path(key)
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                if meta.get("key") != key:
                    return None
                return CachedPreprocess(
                    np.array(data["q"]), meta["info"], {k: float(v) for k, v in meta["logical_cost"].items()}
                )
        except (OSError, ValueError, KeyError):  # missing or corrupt file counts as a miss
            return None

    def _save_disk(self, key: str, entry: CachedPreprocess) -> None:
        if self.directory is None:
            return
        meta = canonical_json({"key": key, "info": json_safe(entry.info), "logical_cost": json_safe(entry.logical_cost)})
        temporary = self.directory / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        np.savez(temporary, q=entry.q, meta=np.array(meta))
        os.replace(temporary, self._path(key))

    # ----- public ------------------------------------------------------------------------------------------------
    def get(self, key: str) -> CachedPreprocess | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                return entry
        entry = self._load_disk(key)
        if entry is not None:
            with self._lock:
                self._remember(key, entry)
        return entry

    def put(self, key: str, entry: CachedPreprocess) -> None:
        with self._lock:
            self._remember(key, entry)
        self._save_disk(key, entry)

    def get_or_compute(self, key: str, compute: Callable[[], CachedPreprocess]) -> CacheOutcome:
        """Return the cached result or compute and store it. ``logical_cost`` is always the first-compute cost."""

        started = time.perf_counter()
        entry = self.get(key)
        if entry is not None:
            with self._lock:
                self.hits += 1
            return CacheOutcome(
                np.array(entry.q, copy=True),
                copy.deepcopy(entry.info),
                dict(entry.logical_cost),
                time.perf_counter() - started,
                True,
            )
        computed = compute()
        self.put(key, computed)
        with self._lock:
            self.misses += 1
        return CacheOutcome(
            np.array(computed.q, copy=True),
            copy.deepcopy(computed.info),
            dict(computed.logical_cost),
            time.perf_counter() - started,
            False,
        )
