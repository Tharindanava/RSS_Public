"""Fixed, versioned, training-derived loss-term scales (design Sec. 8.1).

``s_k = max(Q_0.90(|l_k|), s_min)`` over valid evaluations of term ``k`` at reference candidates (the true frame, the
identity and a few Haar-random frames) on TRAINING cases. The scales are then frozen; the scaled term is ``l_k / s_k``.
Scaling preserves the sign of a term: a negative contrast (kurtosis, NLL, raw KSG estimates) stays negative and is never
clipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from rss_hpe.geometry_torch import haar_frames_torch, source_angles_torch
from rss_hpe.losses.registry import TERMS, TermInputs, evaluate_term
from rss_hpe.records import sha256_hex
from rss_hpe.rng import derive_int_seed

SCALES_FORMAT = "rss_hpe_loss_scales_v1"
SCALE_QUANTILE = 0.90


def _scale_id(scales: Mapping[str, float]) -> str:
    """Hash of the numbers only (``repr`` of a float64 is exact), in sorted term order."""

    return sha256_hex(*(f"{name}={float(value)!r}" for name, value in sorted(scales.items())))[:16]


@dataclass(frozen=True)
class LossScales:
    """Immutable mapping ``term -> s_k``; ``scale_id`` identifies the numbers and enters evaluation cache keys."""

    scales: dict[str, float] = field(hash=False)
    fit_meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    scale_id: str = field(init=False)

    def __post_init__(self) -> None:
        scales = {str(name): float(value) for name, value in self.scales.items()}
        if not scales:
            raise ValueError("LossScales needs at least one term.")
        for name, value in scales.items():
            if name not in TERMS:
                raise ValueError(f"Scale for unregistered term {name!r}.")
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"Scale for {name!r} must be finite and > 0.")
        object.__setattr__(self, "scales", scales)
        object.__setattr__(self, "fit_meta", dict(self.fit_meta))
        object.__setattr__(self, "scale_id", _scale_id(scales))

    @classmethod
    def unit(cls, terms: Iterable[str]) -> "LossScales":
        """All-ones scales (an explicit no-op; useful for tests and for unscaled legacy replication)."""

        return cls({str(term): 1.0 for term in terms}, {"kind": "unit"})

    def __contains__(self, term: str) -> bool:
        return term in self.scales

    def apply(self, term: str, value: Any) -> Any:
        """``value / s_term``; signs are preserved and nothing is clipped. Works on floats, arrays and tensors."""

        try:
            scale = self.scales[term]
        except KeyError as exc:
            raise ValueError(f"No scale fitted for term {term!r}; fitted terms: {sorted(self.scales)}.") from exc
        return value / scale

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": SCALES_FORMAT,
            "scale_id": self.scale_id,
            "scales": dict(sorted(self.scales.items())),
            "term_versions": {name: TERMS[name].version for name in sorted(self.scales)},
            "fit_meta": self.fit_meta,
        }

    def save(self, path: str | os.PathLike[str]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False))
        os.replace(temporary, target)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "LossScales":
        payload = json.loads(Path(path).read_text())
        if payload.get("format") != SCALES_FORMAT:
            raise ValueError(f"Not a loss-scales file (format {payload.get('format')!r}).")
        for name, version in payload.get("term_versions", {}).items():
            if name not in TERMS or TERMS[name].version != version:
                raise ValueError(f"Scale for term {name!r} was fitted for version {version!r}, registry differs.")
        loaded = cls(payload["scales"], payload.get("fit_meta", {}))
        if loaded.scale_id != payload.get("scale_id"):
            raise ValueError("Loss-scales file is corrupt: scale_id does not match its numbers.")
        return loaded


def fit_loss_scales(
    cases: Iterable[tuple[np.ndarray, float, np.ndarray]],
    terms: Sequence[str],
    n_random_frames: int = 8,
    seed: int = 0,
    prior: Any | None = None,
    s_min: float = 1e-6,
    *,
    options: Mapping[str, Any] | None = None,
    device: str | torch.device = "cpu",
) -> LossScales:
    """Fit ``s_k`` on TRAINING cases ``(q_r_preprocessed[N,4], fs, A_true)``.

    Reference candidates per case: ``A_true``, the identity and ``n_random_frames`` Haar frames (drawn from a
    generator keyed on ``(seed, case index)``, so the fit is deterministic and independent of case order effects on the
    other cases). Only valid evaluations contribute; a term without any valid evaluation raises ``ValueError``.
    """

    names = tuple(dict.fromkeys(str(term) for term in terms))
    if not names:
        raise ValueError("terms must not be empty.")
    unknown = [name for name in names if name not in TERMS]
    if unknown:
        raise ValueError(f"Unregistered terms: {unknown}.")
    if "joint_prior" in names and prior is None:
        raise ValueError("Fitting the joint_prior scale requires a prior.")
    if not (math.isfinite(float(s_min)) and float(s_min) > 0.0):
        raise ValueError("s_min must be finite and > 0.")
    dev = torch.device(device)
    absolute: dict[str, list[np.ndarray]] = {name: [] for name in names}
    n_cases = 0
    for index, (q_r, fs, a_true) in enumerate(cases):
        n_cases += 1
        q = torch.as_tensor(np.asarray(q_r, dtype=np.float64), dtype=torch.float64, device=dev)
        generator = torch.Generator().manual_seed(derive_int_seed(int(seed), index, stream="misc"))
        random_frames = haar_frames_torch(int(n_random_frames), generator).to(dev)
        eye = torch.eye(3, dtype=torch.float64, device=dev).unsqueeze(0)
        true = torch.as_tensor(np.asarray(a_true, dtype=np.float64), dtype=torch.float64, device=dev).unsqueeze(0)
        frames = torch.cat((true, eye, random_frames), dim=0)
        with torch.no_grad():
            inputs = TermInputs(q, float(fs), frames, source_angles_torch(q, frames), prior, options or {})
            for name in names:
                value, valid = evaluate_term(name, inputs)
                absolute[name].append(value[valid].abs().cpu().numpy())
    if n_cases == 0:
        raise ValueError("cases is empty.")
    scales: dict[str, float] = {}
    counts: dict[str, int] = {}
    for name in names:
        values = np.concatenate(absolute[name])
        counts[name] = int(values.size)
        if values.size == 0:
            raise ValueError(f"Term {name!r} has no valid evaluation on the supplied cases; cannot fit its scale.")
        scales[name] = max(float(np.quantile(values, SCALE_QUANTILE)), float(s_min))
    meta = {
        "kind": "fitted",
        "quantile": SCALE_QUANTILE,
        "n_cases": n_cases,
        "n_reference_frames_per_case": 2 + int(n_random_frames),
        "n_valid_evaluations": counts,
        "seed": int(seed),
        "s_min": float(s_min),
    }
    return LossScales(scales, meta)
