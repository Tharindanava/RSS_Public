"""Parent-group splits: stratified by regime, largest-remainder counts, deterministic from the ``split`` stream.

Splits are assigned to *parent groups* before any frame/noise variant exists, so all variants of a parent (which share
the clean waveform) always land in the same split. Each regime is split in proportion to the requested fractions
(per-regime counts differ from the ideal by less than one parent), while the global counts equal the largest-remainder
apportionment of ``N * fraction`` exactly (7000/1500/1500 for 10,000 parents).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from rss_hpe.rng import generator

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
DEFAULT_SPLIT_FRACTIONS: tuple[float, float, float] = (0.70, 0.15, 0.15)


def largest_remainder(total: int, fractions: Sequence[float]) -> tuple[int, ...]:
    """Hamilton apportionment of ``total`` items to ``fractions`` (which must sum to 1)."""

    frac = np.asarray(fractions, dtype=np.float64)
    if frac.ndim != 1 or np.any(frac < 0.0) or abs(float(frac.sum()) - 1.0) > 1e-9:
        raise ValueError("Split fractions must be non-negative and sum to 1.")
    quota = total * frac
    counts = np.floor(quota + 1e-12).astype(int)
    leftover = int(total - counts.sum())
    if leftover > 0:
        order = np.argsort(-(quota - counts), kind="stable")
        counts[order[:leftover]] += 1
    return tuple(int(c) for c in counts)


def assign_splits(
    parent_ids: Sequence[int],
    regimes: Sequence[str],
    fractions: Sequence[float] = DEFAULT_SPLIT_FRACTIONS,
    *,
    master_seed: int = 0,
    names: Sequence[str] = SPLIT_NAMES,
) -> dict[int, str]:
    """Map every parent id to a split name, stratified by regime."""

    ids = [int(p) for p in parent_ids]
    if len(ids) != len(regimes) or len(set(ids)) != len(ids):
        raise ValueError("parent_ids must be unique and match regimes in length.")
    if len(names) != len(fractions):
        raise ValueError("One split name per fraction is required.")
    rng = generator(master_seed, 0, 0, "split")
    n_splits = len(names)
    global_target = np.asarray(largest_remainder(len(ids), fractions), dtype=int)

    by_regime: dict[str, list[int]] = {}
    for parent, regime in zip(ids, regimes):
        by_regime.setdefault(str(regime), []).append(parent)

    quota: dict[str, np.ndarray] = {}
    floors: dict[str, np.ndarray] = {}
    for regime in sorted(by_regime):
        q = len(by_regime[regime]) * np.asarray(fractions, dtype=np.float64)
        quota[regime] = q
        floors[regime] = np.floor(q + 1e-12).astype(int)
    totals = sum(floors.values()) if floors else np.zeros(n_splits, dtype=int)
    capacity = global_target - totals  # remaining items each split may still receive
    need = {regime: len(by_regime[regime]) - int(floors[regime].sum()) for regime in by_regime}

    # Hand out the leftover units by decreasing fractional remainder (random tie-break), at most one per cell.
    cells = [
        (float(quota[r][s] - floors[r][s]), float(rng.random()), r, s) for r in sorted(by_regime) for s in range(n_splits)
    ]
    cells.sort(key=lambda cell: (-cell[0], cell[1]))
    extra = {regime: np.zeros(n_splits, dtype=int) for regime in by_regime}
    for _, _, regime, s in cells:
        if need[regime] > 0 and capacity[s] > 0:
            extra[regime][s] += 1
            need[regime] -= 1
            capacity[s] -= 1
    for regime in sorted(by_regime):  # fallback (rare): any split with spare capacity
        while need[regime] > 0:
            s = int(np.argmax(capacity))
            extra[regime][s] += 1
            need[regime] -= 1
            capacity[s] -= 1

    assignment: dict[int, str] = {}
    for regime in sorted(by_regime):
        members = np.asarray(sorted(by_regime[regime]), dtype=np.int64)
        shuffled = members[rng.permutation(members.size)]
        counts = floors[regime] + extra[regime]
        cursor = 0
        for s, count in enumerate(counts):
            for parent in shuffled[cursor : cursor + int(count)]:
                assignment[int(parent)] = str(names[s])
            cursor += int(count)
    return assignment


def split_parent_lists(assignment: Mapping[int, str], names: Sequence[str] = SPLIT_NAMES) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {str(name): [] for name in names}
    for parent, split in assignment.items():
        result[str(split)].append(int(parent))
    return {name: sorted(parents) for name, parents in result.items()}
