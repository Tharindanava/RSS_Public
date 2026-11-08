"""Stored observer-feature tables: raw features + availability masks + per-case public context.

``build-features`` extracts features once per record (public observer information only) and stores them next to the
per-case :class:`~rss_hpe.actions.CaseContext` facts needed for action masks. Training reads normalised rows from
this table; inference recomputes the same features directly from an observer file and applies the SAME fitted
statistics, so both paths agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from rss_hpe.actions import CaseContext
from rss_hpe.checkpoint import atomic_write_bytes

MAX_WINDOWS = 8
TABLE_VERSION = 1


def context_to_arrays(contexts: Sequence[CaseContext]) -> dict[str, np.ndarray]:
    windows = np.zeros((len(contexts), MAX_WINDOWS), dtype=np.int32)
    for i, ctx in enumerate(contexts):
        menu = ctx.window_menu[:MAX_WINDOWS]
        windows[i, : len(menu)] = menu
    return {
        "ctx_n": np.asarray([c.n_samples for c in contexts], dtype=np.int64),
        "ctx_fs": np.asarray([c.fs for c in contexts], dtype=np.float64),
        "ctx_windows": windows,
        "ctx_legacy_ok": np.asarray([c.legacy_ssa_ok for c in contexts], dtype=bool),
        "ctx_known_rest": np.asarray([c.has_known_rest for c in contexts], dtype=bool),
    }


def contexts_from_arrays(data) -> tuple[CaseContext, ...]:
    out = []
    for i in range(len(data["ctx_n"])):
        menu = tuple(int(v) for v in data["ctx_windows"][i] if int(v) > 0)
        out.append(
            CaseContext(
                n_samples=int(data["ctx_n"][i]),
                fs=float(data["ctx_fs"][i]),
                window_menu=menu,
                legacy_ssa_ok=bool(data["ctx_legacy_ok"][i]),
                has_known_rest=bool(data["ctx_known_rest"][i]),
            )
        )
    return tuple(out)


def save_feature_table(
    path: str | Path,
    case_ids: Sequence[str],
    values: np.ndarray,
    available: np.ndarray,
    contexts: Sequence[CaseContext],
    *,
    schema_hash: str,
) -> Path:
    import io

    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        case_ids=np.asarray(list(case_ids), dtype=str),
        values=np.asarray(values, dtype=np.float64),
        available=np.asarray(available, dtype=bool),
        schema_hash=np.asarray(schema_hash),
        table_version=np.asarray(TABLE_VERSION),
        **context_to_arrays(contexts),
    )
    return atomic_write_bytes(path, buffer.getvalue())


@dataclass
class FeatureTable:
    case_ids: tuple[str, ...]
    x: np.ndarray  # [M, D' + D] float32: normalised features then availability mask
    contexts: tuple[CaseContext, ...]
    schema_hash: str

    def __post_init__(self) -> None:
        self._index = {cid: i for i, cid in enumerate(self.case_ids)}

    def __len__(self) -> int:
        return len(self.case_ids)

    def rows(self, case_ids: Sequence[str]) -> tuple[np.ndarray, list[CaseContext]]:
        idx = [self._index[c] for c in case_ids]
        return self.x[idx], [self.contexts[i] for i in idx]

    @classmethod
    def load(cls, path: str | Path, stats) -> "FeatureTable":
        data = np.load(path, allow_pickle=False)
        if int(data["table_version"]) != TABLE_VERSION:
            raise ValueError("Unsupported feature-table version.")
        schema_hash = str(data["schema_hash"])
        if schema_hash != stats.schema_hash:
            raise ValueError(f"Feature table schema {schema_hash} does not match the fitted statistics {stats.schema_hash}.")
        norm, mask = stats.transform(data["values"], data["available"])
        x = np.concatenate([norm, mask.astype(np.float32)], axis=1).astype(np.float32)
        return cls(tuple(str(c) for c in data["case_ids"]), x, contexts_from_arrays(data), schema_hash)

    @classmethod
    def from_arrays(cls, case_ids, values, available, contexts, stats) -> "FeatureTable":
        norm, mask = stats.transform(values, available)
        x = np.concatenate([norm, mask.astype(np.float32)], axis=1).astype(np.float32)
        return cls(tuple(case_ids), x, tuple(contexts), stats.schema_hash)


def policy_input(stats, values: np.ndarray, available: np.ndarray) -> np.ndarray:
    """Network input ``concat(normalised features, availability mask)`` for one or more raw feature rows."""

    values = np.atleast_2d(values)
    available = np.atleast_2d(available)
    norm, mask = stats.transform(values, available)
    return np.concatenate([norm, mask.astype(np.float32)], axis=1).astype(np.float32)
