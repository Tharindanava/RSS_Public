"""Typed records that cross module boundaries.

``ObserverRecord`` is the only object that reaches the feature extractor, the policy and the RSS runner. ``CaseTruth``
holds everything private to the simulator and the evaluator. The two are deliberately separate types stored in
separate files (``observer/<case_id>.npz`` and ``truth/<case_id>.npz``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Mapping

import numpy as np

# Fields an observer record may expose. Anything else (family names, true SNR, true bias, actual source correlation,
# A_true, ...) is evaluator metadata and must never be read by features, the policy or the runner.
PUBLIC_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "sampling_hz",
        "n_samples",
        "duration_s",
        "bias_protocol",  # "none" | "known_rest"
        "has_rest_reference",
        "rest_reference_convention",
        "quaternion_order",
        "units",
        "calibration_version",
    }
)

BIAS_MODES: tuple[str, ...] = ("none", "known_rest")
STATUS_VALUES: tuple[str, ...] = ("success", "invalid", "timeout", "numerical_failure")


def _canonical_json(value: Any) -> str:
    def default(obj: Any) -> Any:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (set, frozenset, tuple)):
            return list(obj)
        raise TypeError(f"Cannot serialise {type(obj)!r}")

    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=default, allow_nan=False)


def canonical_json(value: Any) -> str:
    """Stable JSON used for cache keys and manifests (sorted keys, no NaN)."""

    return _canonical_json(value)


def sha256_hex(*parts: bytes | str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


@dataclass(frozen=True)
class ObserverRecord:
    """A public observer recording: timestamps, measured quaternions, sampling rate and public calibration fields."""

    case_id: str  # logging identifier only; never an input feature
    t: np.ndarray  # [N] seconds, uniform
    q_r: np.ndarray  # [N, 4] wxyz, measured (possibly corrupted)
    fs: float
    public_metadata: Mapping[str, Any] = field(default_factory=dict)
    rest_mask: np.ndarray | None = None  # [N] bool; samples known to be at the reference rest pose
    rest_reference: np.ndarray | None = None  # [4] wxyz clean orientation q0 during rest (public calibration)

    def __post_init__(self) -> None:
        t = np.asarray(self.t, dtype=np.float64)
        q = np.asarray(self.q_r, dtype=np.float64)
        if t.ndim != 1 or q.ndim != 2 or q.shape != (t.shape[0], 4):
            raise ValueError("ObserverRecord expects t [N] and q_r [N,4].")
        if t.shape[0] < 8:
            raise ValueError("ObserverRecord needs at least 8 samples.")
        if not (np.isfinite(t).all() and np.isfinite(q).all()):
            raise ValueError("ObserverRecord contains non-finite values.")
        if not (math.isfinite(float(self.fs)) and float(self.fs) > 0.0):
            raise ValueError("fs must be finite and > 0.")
        steps = np.diff(t)
        if np.any(steps <= 0.0) or not np.allclose(steps, 1.0 / float(self.fs), rtol=1e-6, atol=1e-9):
            raise ValueError("Timestamps must be strictly increasing and uniform at 1/fs.")
        norms = np.linalg.norm(q, axis=1)
        if np.any(norms < 1e-9) or not np.allclose(norms, 1.0, atol=1e-6):
            raise ValueError("Measured quaternions must be unit norm.")
        unknown = set(self.public_metadata) - PUBLIC_METADATA_KEYS
        if unknown:
            raise ValueError(f"Non-public metadata keys on an observer record: {sorted(unknown)}")
        if self.rest_mask is not None:
            mask = np.asarray(self.rest_mask, dtype=bool)
            if mask.shape != t.shape:
                raise ValueError("rest_mask must have shape [N].")
            object.__setattr__(self, "rest_mask", mask)
        if self.rest_reference is not None:
            ref = np.asarray(self.rest_reference, dtype=np.float64)
            if ref.shape != (4,) or abs(float(np.linalg.norm(ref)) - 1.0) > 1e-6:
                raise ValueError("rest_reference must be a unit quaternion [4].")
            object.__setattr__(self, "rest_reference", ref)
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "q_r", q)
        object.__setattr__(self, "fs", float(self.fs))

    @property
    def n_samples(self) -> int:
        return int(self.t.shape[0])

    @property
    def bias_protocol(self) -> str:
        return str(self.public_metadata.get("bias_protocol", "none"))

    @property
    def has_known_rest(self) -> bool:
        return (
            self.rest_mask is not None
            and self.rest_reference is not None
            and int(np.count_nonzero(self.rest_mask)) >= 4
        )

    def content_hash(self) -> str:
        """Hash of everything a runner may read; the case id is deliberately excluded."""

        return sha256_hex(
            np.ascontiguousarray(self.t).tobytes(),
            np.ascontiguousarray(self.q_r).tobytes(),
            repr(self.fs),
            _canonical_json(dict(self.public_metadata)),
            b"" if self.rest_mask is None else np.ascontiguousarray(self.rest_mask).tobytes(),
            b"" if self.rest_reference is None else np.ascontiguousarray(self.rest_reference).tobytes(),
        )


@dataclass(frozen=True)
class CaseTruth:
    """Private ground truth of one synthetic case (training targets, rewards and evaluation only)."""

    theta_s: np.ndarray  # [N, 3] clean source angles, radians
    a_true: np.ndarray  # [3, 3] proper orthogonal unmixing frame, v_s = A v_r
    q_r_clean: np.ndarray  # [N, 4] clean observer quaternions
    private_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        theta = np.asarray(self.theta_s, dtype=np.float64)
        q = np.asarray(self.q_r_clean, dtype=np.float64)
        a = np.asarray(self.a_true, dtype=np.float64)
        if theta.ndim != 2 or theta.shape[1] != 3 or q.shape != (theta.shape[0], 4) or a.shape != (3, 3):
            raise ValueError("CaseTruth expects theta_s [N,3], q_r_clean [N,4], a_true [3,3].")
        object.__setattr__(self, "theta_s", theta)
        object.__setattr__(self, "q_r_clean", q)
        object.__setattr__(self, "a_true", a)


@dataclass(frozen=True)
class SSASpec:
    enabled: bool = False
    implementation: str | None = None  # "legacy" | "quaternion_mssa"; None when disabled
    window: int | None = None  # samples
    rank: int | None = None  # MSSA retained rank; legacy: number of non-drift components kept (None = all)

    def __post_init__(self) -> None:
        if not self.enabled:
            if self.implementation is not None or self.window is not None or self.rank is not None:
                raise ValueError("Inactive SSA branch must carry no parameters (canonical form).")
            return
        if self.implementation not in ("legacy", "quaternion_mssa"):
            raise ValueError("SSA implementation must be 'legacy' or 'quaternion_mssa'.")
        if self.window is None or int(self.window) < 4:
            raise ValueError("SSA window must be an integer >= 4.")
        if self.implementation == "quaternion_mssa" and (self.rank is None or int(self.rank) < 1):
            raise ValueError("Quaternion MSSA needs a retained rank >= 1.")
        if self.rank is not None and int(self.rank) < 1:
            raise ValueError("SSA rank must be >= 1.")

    def canonical(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}
        return {
            "enabled": True,
            "implementation": self.implementation,
            "window": int(self.window),
            "rank": None if self.rank is None else int(self.rank),
        }


@dataclass(frozen=True)
class HPEConfig:
    """A complete, decoded RSS configuration ``h``. Inactive branches are absent from :meth:`canonical`."""

    ssa: SSASpec
    omega0: tuple[float, float, float]
    optimizer: str
    optimizer_params: Mapping[str, float | int]
    loss_recipe: str
    work_units: int
    loss_weights: Mapping[str, float] | None = None  # simplex weights over the recipe's active terms (continuous mode)
    bias_mode: str = "none"
    backend: str = "auto"  # "auto" | "legacy" | "hpe"
    restarts: int | None = None  # gradient optimizers only; None for population solvers

    def __post_init__(self) -> None:
        omega = tuple(float(v) for v in self.omega0)
        if len(omega) != 3 or not all(math.isfinite(v) for v in omega):
            raise ValueError("omega0 must contain three finite values.")
        object.__setattr__(self, "omega0", omega)
        if self.bias_mode not in BIAS_MODES:
            raise ValueError(f"bias_mode must be one of {BIAS_MODES}.")
        if self.backend not in ("auto", "legacy", "hpe"):
            raise ValueError("backend must be 'auto', 'legacy' or 'hpe'.")
        if int(self.work_units) < 1:
            raise ValueError("work_units must be >= 1.")
        if self.loss_weights is not None:
            weights = {str(k): float(v) for k, v in self.loss_weights.items()}
            if not weights or any(v <= 0.0 or not math.isfinite(v) for v in weights.values()):
                raise ValueError("Active loss weights must be finite and > 0.")
            if abs(sum(weights.values()) - 1.0) > 1e-6:
                raise ValueError("Loss weights must lie on the simplex (sum to 1).")
            object.__setattr__(self, "loss_weights", weights)
        object.__setattr__(self, "optimizer_params", dict(self.optimizer_params))

    def canonical(self) -> dict[str, Any]:
        """Canonical dictionary used for cache identity: only active choices are present, floats are rounded."""

        def clean(value: Any) -> Any:
            if isinstance(value, float):
                return float(f"{value:.10g}")
            if isinstance(value, (np.floating,)):
                return float(f"{float(value):.10g}")
            if isinstance(value, (np.integer,)):
                return int(value)
            return value

        out: dict[str, Any] = {
            "ssa": self.ssa.canonical(),
            "bias_mode": self.bias_mode,
            "omega0": [clean(v) for v in self.omega0],
            "optimizer": self.optimizer,
            "optimizer_params": {k: clean(v) for k, v in sorted(self.optimizer_params.items())},
            "loss_recipe": self.loss_recipe,
            "work_units": int(self.work_units),
            "backend": self.backend,
        }
        if self.restarts is not None:
            out["restarts"] = int(self.restarts)
        if self.loss_weights is not None:
            out["loss_weights"] = {k: clean(v) for k, v in sorted(self.loss_weights.items())}
        return out

    def config_id(self) -> str:
        return sha256_hex(_canonical_json(self.canonical()))[:16]

    @classmethod
    def from_canonical(cls, data: Mapping[str, Any]) -> "HPEConfig":
        """Inverse of :meth:`canonical` (used to ship configurations to worker processes and read archives)."""

        ssa = data["ssa"]
        spec = (
            SSASpec(True, ssa["implementation"], int(ssa["window"]), ssa["rank"])
            if ssa.get("enabled")
            else SSASpec(False)
        )
        return cls(
            ssa=spec,
            omega0=tuple(data["omega0"]),
            optimizer=data["optimizer"],
            optimizer_params=dict(data["optimizer_params"]),
            loss_recipe=data["loss_recipe"],
            work_units=int(data["work_units"]),
            loss_weights=data.get("loss_weights"),
            bias_mode=data.get("bias_mode", "none"),
            backend=data.get("backend", "auto"),
            restarts=data.get("restarts"),
        )


@dataclass
class HPEResult:
    theta_hat: np.ndarray | None  # [N, 3]
    a_hat: np.ndarray | None  # [3, 3]
    q_r_preprocessed: np.ndarray | None  # [N, 4]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    cost: dict[str, float] = field(default_factory=dict)
    status: str = "success"
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if self.status not in STATUS_VALUES:
            raise ValueError(f"status must be one of {STATUS_VALUES}.")

    @property
    def ok(self) -> bool:
        return self.status == "success" and self.theta_hat is not None
