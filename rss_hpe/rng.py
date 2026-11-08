"""Deterministic, independent random streams.

Every random draw in the pipeline comes from a ``numpy.random.SeedSequence`` built from integers only (never from
Python's process-randomised ``hash``). A case has separate streams for the waveform, the source-observer frame,
the sensor corruption and the solver; the outer policy has its own stream. Changing one stream (for example the
solver seed) never alters another (for example the waveform).
"""

from __future__ import annotations

import numpy as np

STREAMS: tuple[str, ...] = (
    "waveform",
    "frame",
    "corruption",
    "solver",
    "policy",
    "split",
    "prior",
    "features",
    "misc",
)
_STREAM_INDEX = {name: index for index, name in enumerate(STREAMS)}


def stream_index(stream: str) -> int:
    try:
        return _STREAM_INDEX[stream]
    except KeyError as exc:
        raise ValueError(f"Unknown RNG stream {stream!r}; expected one of {STREAMS}.") from exc


def seed_sequence(master_seed: int, parent_id: int, variant_id: int, stream: str) -> np.random.SeedSequence:
    """``SeedSequence([master_seed, parent_id, variant_id, stream_index])``."""

    return np.random.SeedSequence([int(master_seed), int(parent_id), int(variant_id), stream_index(stream)])


def generator(master_seed: int, parent_id: int, variant_id: int, stream: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed_sequence(master_seed, parent_id, variant_id, stream)))


def derive_int_seed(master_seed: int, *keys: int, stream: str = "solver") -> int:
    """A reproducible 32-bit integer seed for libraries that need one (torch, scipy, legacy ``pso_seed``)."""

    sequence = np.random.SeedSequence([int(master_seed), stream_index(stream), *(int(k) for k in keys)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def solver_seed(master_seed: int, case_index: int, seed_slot: int) -> int:
    """Solver seed for evaluation ``seed_slot`` of a case. Independent of the actor's decisions by construction."""

    return derive_int_seed(master_seed, case_index, seed_slot, stream="solver")


def policy_generator(master_seed: int, training_seed: int = 0) -> np.random.Generator:
    return generator(master_seed, int(training_seed), 0, "policy")
