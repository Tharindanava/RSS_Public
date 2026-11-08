"""Observer-only feature bank, schema and fitted (train-only) normalisation (design Sec. 5, 15.2).

``FeatureBank.extract`` is a pure, deterministic function of an :class:`ObserverRecord`; it takes nothing else, so no
truth, simulator metadata or case identifier can reach a feature. The schema (names, group slices, version, hash) is
fixed by the :class:`FeatureConfig` alone: per-record availability varies only through the boolean mask, never the
layout. :class:`FittedFeatureStats` holds every dataset-level quantity (robust/standard scaling and optional PCA); it is
fitted on training arrays passed by the caller and persisted with its schema hash.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pywt

from rss_hpe.records import ObserverRecord, canonical_json, sha256_hex

from . import covariance, dynamics, geometry_feats, polynomial, spectral, wavelet

FEATURE_BANK_VERSION = "rss_hpe_features_v1"
GROUP_ORDER: tuple[str, ...] = (
    "geometry",
    "fourier",
    "cross_spectral",
    "chebyshev",
    "wavelet",
    "covariance",
    "edmd",
    "metadata",
)


# --------------------------------------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureConfig:
    """Switchable feature groups and their declared parameters (strictly validated)."""

    fourier: bool = True
    chebyshev: bool = True
    chebyshev_degree: int = 15
    wavelet: bool = True
    wavelet_name: str = "db4"
    wavelet_boundary: str = "symmetric"
    covariance: bool = True
    edmd: bool = False
    edmd_dictionary: str = "linear_delay"
    geometry: bool = True
    metadata: bool = True
    raw_cnn: bool = False
    raw_length: int = 512
    welch: bool = False
    n_raw_points: int = 16
    # Additions beyond the base contract (all defaulted):
    cross_spectral: bool = True  # signed cross-spectral summaries; only active together with ``fourier``
    welch_segment_s: float = 4.0
    welch_overlap: float = 0.5
    edmd_delay_s: float = 0.05
    edmd_ridge: float = 1e-6

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type in ("bool",):
                if not isinstance(value, bool):
                    raise ValueError(f"FeatureConfig.{f.name} must be a bool, got {value!r}.")
            elif f.type in ("int",):
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                    raise ValueError(f"FeatureConfig.{f.name} must be an int, got {value!r}.")
                object.__setattr__(self, f.name, int(value))
            elif f.type in ("float",):
                if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                    raise ValueError(f"FeatureConfig.{f.name} must be a number, got {value!r}.")
                object.__setattr__(self, f.name, float(value))
            elif f.type in ("str",) and not isinstance(value, str):
                raise ValueError(f"FeatureConfig.{f.name} must be a str, got {value!r}.")
        if not 3 <= self.chebyshev_degree <= 63:
            raise ValueError("chebyshev_degree must lie in [3, 63].")
        if self.wavelet_name not in pywt.wavelist(kind="discrete"):
            raise ValueError(f"Unknown discrete wavelet {self.wavelet_name!r}.")
        if self.wavelet_boundary not in pywt.Modes.modes:
            raise ValueError(f"wavelet_boundary must be one of {pywt.Modes.modes}.")
        if self.edmd_dictionary not in dynamics.DICTIONARIES:
            raise ValueError(f"edmd_dictionary must be one of {dynamics.DICTIONARIES}.")
        if self.raw_length < 16:
            raise ValueError("raw_length must be >= 16 (512 or 1024 recommended).")
        if self.n_raw_points < 0:
            raise ValueError("n_raw_points must be >= 0.")
        if not 0.25 <= self.welch_segment_s <= 60.0:
            raise ValueError("welch_segment_s must lie in [0.25, 60] seconds.")
        if not 0.0 <= self.welch_overlap < 1.0:
            raise ValueError("welch_overlap must lie in [0, 1).")
        if not 0.0 < self.edmd_delay_s <= 5.0:
            raise ValueError("edmd_delay_s must lie in (0, 5] seconds.")
        if not 0.0 <= self.edmd_ridge <= 1.0:
            raise ValueError("edmd_ridge must lie in [0, 1].")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "FeatureConfig":
        """Build from a mapping; unknown keys raise, missing keys take their defaults."""

        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"Unknown FeatureConfig keys: {unknown}; known keys are {sorted(known)}.")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def enabled_groups(self) -> tuple[str, ...]:
        flags = {
            "geometry": self.geometry,
            "fourier": self.fourier,
            "cross_spectral": self.fourier and self.cross_spectral,
            "chebyshev": self.chebyshev,
            "wavelet": self.wavelet,
            "covariance": self.covariance,
            "edmd": self.edmd,
            "metadata": self.metadata,
        }
        return tuple(g for g in GROUP_ORDER if flags[g])


# --------------------------------------------------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureSchema:
    names: tuple[str, ...]
    groups: dict[str, tuple[int, int]]  # group -> [start, stop)
    version: str
    dim: int

    def __post_init__(self) -> None:
        if len(self.names) != self.dim:
            raise ValueError("FeatureSchema.dim must equal len(names).")

    def schema_hash(self) -> str:
        payload = {
            "names": list(self.names),
            "groups": {k: list(v) for k, v in self.groups.items()},
            "version": self.version,
            "dim": self.dim,
        }
        return sha256_hex(canonical_json(payload))

    def __hash__(self) -> int:  # the dict field makes the generated hash unusable
        return hash(self.schema_hash())

    def group_slice(self, group: str) -> slice:
        start, stop = self.groups[group]
        return slice(start, stop)

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError as exc:
            raise KeyError(f"Unknown feature {name!r}.") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "groups": {k: list(v) for k, v in self.groups.items()},
            "version": self.version,
            "dim": self.dim,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FeatureSchema":
        return cls(
            names=tuple(d["names"]),
            groups={k: (int(v[0]), int(v[1])) for k, v in d["groups"].items()},
            version=str(d["version"]),
            dim=int(d["dim"]),
        )


@dataclass(frozen=True)
class RawFeatures:
    values: np.ndarray  # float64 [D], finite
    available: np.ndarray  # bool [D]; unavailable entries carry value 0.0
    timings: dict[str, float]  # seconds per group, plus "prepare" and "total"


def _group_names(group: str, config: FeatureConfig) -> tuple[str, ...]:
    if group == "geometry":
        return geometry_feats.geometry_feature_names(config.n_raw_points)
    if group == "fourier":
        return spectral.fourier_feature_names()
    if group == "cross_spectral":
        return spectral.cross_spectral_feature_names()
    if group == "chebyshev":
        return polynomial.chebyshev_feature_names()
    if group == "wavelet":
        return wavelet.wavelet_feature_names()
    if group == "covariance":
        return covariance.covariance_feature_names()
    if group == "edmd":
        return dynamics.edmd_feature_names()
    if group == "metadata":
        return geometry_feats.metadata_feature_names()
    raise KeyError(group)


def build_schema(config: FeatureConfig) -> FeatureSchema:
    names: list[str] = []
    groups: dict[str, tuple[int, int]] = {}
    for group in config.enabled_groups():
        start = len(names)
        names.extend(_group_names(group, config))
        groups[group] = (start, len(names))
    if not names:
        raise ValueError("FeatureConfig enables no feature group.")
    fingerprint = sha256_hex(canonical_json(config.to_dict()))[:12]
    return FeatureSchema(
        names=tuple(names), groups=groups, version=f"{FEATURE_BANK_VERSION}+{fingerprint}", dim=len(names)
    )


# --------------------------------------------------------------------------------------------------------------------
# bank
# --------------------------------------------------------------------------------------------------------------------
class FeatureBank:
    """Deterministic observer-only feature extractor."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        self._schema = build_schema(self.config)

    @property
    def schema(self) -> FeatureSchema:
        return self._schema

    def extract(self, observer: ObserverRecord) -> RawFeatures:
        if not isinstance(observer, ObserverRecord):
            raise TypeError("FeatureBank.extract accepts only an ObserverRecord (no truth, no simulator objects).")
        cfg = self.config
        clock = time.perf_counter
        t_start = clock()
        timings: dict[str, float] = {}
        prep = geometry_feats.prepare_record(observer)
        timings["prepare"] = clock() - t_start
        spec = None
        blocks: list[tuple[np.ndarray, np.ndarray]] = []
        for group in self._schema.groups:
            t0 = clock()
            if group == "geometry":
                block = geometry_feats.geometry_features(prep, cfg.n_raw_points)
            elif group in ("fourier", "cross_spectral"):
                if spec is None:
                    spec = spectral.compute_spectra(
                        prep.qc, prep.fs, welch=cfg.welch, segment_s=cfg.welch_segment_s, overlap=cfg.welch_overlap
                    )
                block = (
                    spectral.fourier_features(spec) if group == "fourier" else spectral.cross_spectral_features(spec)
                )
            elif group == "chebyshev":
                block = polynomial.chebyshev_features(prep.t, prep.qc, cfg.chebyshev_degree)
            elif group == "wavelet":
                block = wavelet.wavelet_features(prep.qc, cfg.wavelet_name, cfg.wavelet_boundary)
            elif group == "covariance":
                block = covariance.covariance_features(prep.qc)
            elif group == "edmd":
                block = dynamics.edmd_features(
                    prep.q[:, 1:],
                    prep.fs,
                    delay_s=cfg.edmd_delay_s,
                    dictionary=cfg.edmd_dictionary,
                    ridge=cfg.edmd_ridge,
                )
            else:  # metadata
                block = geometry_feats.metadata_features(observer, prep)
            width = self._schema.groups[group][1] - self._schema.groups[group][0]
            if block[0].shape != (width,) or block[1].shape != (width,):
                raise RuntimeError(f"Feature group {group!r} produced {block[0].shape}, schema expects ({width},).")
            blocks.append(block)
            timings[group] = clock() - t0
        values = np.concatenate([b[0] for b in blocks]).astype(np.float64, copy=False)
        available = np.concatenate([b[1] for b in blocks]).astype(bool, copy=False)
        available &= np.isfinite(values)
        values = np.where(available, values, 0.0)
        timings["total"] = clock() - t_start
        return RawFeatures(values=values, available=available, timings=timings)

    def extract_many(
        self, observers: Iterable[ObserverRecord], workers: int = 1
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stack features of many records in input order: ``values [M, D]`` and ``available [M, D]``."""

        records = list(observers)
        dim = self._schema.dim
        if not records:
            return np.zeros((0, dim)), np.zeros((0, dim), dtype=bool)
        if workers > 1:
            with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                results = list(pool.map(self.extract, records))
        else:
            results = [self.extract(r) for r in records]
        return np.stack([r.values for r in results]), np.stack([r.available for r in results])

    def raw_sequence(self, observer: ObserverRecord) -> tuple[np.ndarray, int]:
        """Sign-coherent quaternion sequence ``[4, raw_length]`` float32 and its valid length (``raw_cnn`` branch)."""

        if not isinstance(observer, ObserverRecord):
            raise TypeError("FeatureBank.raw_sequence accepts only an ObserverRecord.")
        prep = geometry_feats.prepare_record(observer)
        return geometry_feats.resample_sequence(prep.q, self.config.raw_length)


# --------------------------------------------------------------------------------------------------------------------
# fitted normalisation (train-only)
# --------------------------------------------------------------------------------------------------------------------
_SCALE_FLOOR = 1e-12
_IQR_TO_SIGMA = 0.7413
METHODS = ("robust", "standard")


def _atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _stat_paths(path: str | Path) -> tuple[Path, Path]:
    p = Path(path)
    name = p.name
    for suffix in (".npz", ".json"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return p.with_name(name + ".npz"), p.with_name(name + ".json")


class FittedFeatureStats:
    """Dataset-level feature normalisation fitted on TRAINING data only, with optional PCA.

    ``transform`` returns ``(features, mask)``: normalised float32 features (exactly 0 for unavailable entries, clipped
    to ``+-clip``; optionally PCA-projected) and the boolean availability mask ``[.., D]``. A policy network should
    consume ``concat(features, mask.astype(float32))``.
    """

    def __init__(
        self,
        *,
        schema_hash: str,
        method: str,
        loc: np.ndarray,
        scale: np.ndarray,
        n_available: np.ndarray,
        clip: float,
        n_fit: int,
        fitted_on_hash: str,
        pca_mean: np.ndarray | None = None,
        pca_components: np.ndarray | None = None,
        pca_explained_ratio: np.ndarray | None = None,
        feature_names_hash: str = "",
    ) -> None:
        self.schema_hash = str(schema_hash)
        self.method = str(method)
        self.loc = np.asarray(loc, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.n_available = np.asarray(n_available, dtype=np.int64)
        self.clip = float(clip)
        self.n_fit = int(n_fit)
        self.fitted_on_hash = str(fitted_on_hash)
        self.pca_mean = None if pca_mean is None else np.asarray(pca_mean, dtype=np.float64)
        self.pca_components = None if pca_components is None else np.asarray(pca_components, dtype=np.float64)
        self.pca_explained_ratio = (
            None if pca_explained_ratio is None else np.asarray(pca_explained_ratio, dtype=np.float64)
        )
        self.feature_names_hash = str(feature_names_hash)

    # -- dimensions -------------------------------------------------------------------------------------------------
    @property
    def input_dim(self) -> int:
        return int(self.loc.shape[0])

    @property
    def mask_dim(self) -> int:
        return self.input_dim

    @property
    def output_dim(self) -> int:
        return self.input_dim if self.pca_components is None else int(self.pca_components.shape[0])

    # -- fit --------------------------------------------------------------------------------------------------------
    @classmethod
    def fit(
        cls,
        values: np.ndarray,
        available: np.ndarray,
        schema: FeatureSchema,
        *,
        method: str = "robust",
        pca_components: int | None = None,
        pca_variance: float | None = None,
        clip: float = 10.0,
        fit_id: str | None = None,
        case_ids: Sequence[str] | None = None,
    ) -> "FittedFeatureStats":
        """Fit per-feature location/scale (available entries only) and optional PCA on the arrays passed in.

        The caller must pass TRAINING data only. ``fitted_on_hash`` is ``fit_id`` if given, else the sha256 of the
        sorted ``case_ids``, else a content hash of the training arrays.
        """

        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}.")
        if pca_components is not None and pca_variance is not None:
            raise ValueError("Give at most one of pca_components and pca_variance.")
        if not clip > 0.0:
            raise ValueError("clip must be positive.")
        x = np.asarray(values, dtype=np.float64)
        a = np.asarray(available, dtype=bool)
        if x.ndim != 2 or x.shape != a.shape or x.shape[1] != schema.dim:
            raise ValueError(f"Expected values/available of shape [M, {schema.dim}], got {x.shape} / {a.shape}.")
        if x.shape[0] < 2:
            raise ValueError("Need at least two training records to fit feature statistics.")
        a = a & np.isfinite(x)
        count = a.sum(axis=0)
        masked = np.where(a, x, np.nan)
        loc = np.zeros(schema.dim)
        scale = np.ones(schema.dim)
        have = count >= 2
        if method == "robust":
            q25, q50, q75 = np.nanquantile(masked[:, have], [0.25, 0.5, 0.75], axis=0)
            loc[have] = q50
            scale[have] = (q75 - q25) * _IQR_TO_SIGMA
        else:
            loc[have] = np.nanmean(masked[:, have], axis=0)
            scale[have] = np.nanstd(masked[:, have], axis=0)
        scale = np.where(scale < _SCALE_FLOOR, 1.0, scale)
        if fit_id is not None:
            fitted_on = str(fit_id)
        elif case_ids is not None:
            fitted_on = sha256_hex(canonical_json(sorted(str(c) for c in case_ids)))
        else:
            fitted_on = sha256_hex(np.ascontiguousarray(np.where(a, x, 0.0)).tobytes(), np.ascontiguousarray(a).tobytes())
        stats = cls(
            schema_hash=schema.schema_hash(),
            method=method,
            loc=loc,
            scale=scale,
            n_available=count,
            clip=clip,
            n_fit=int(x.shape[0]),
            fitted_on_hash=fitted_on,
            feature_names_hash=sha256_hex(canonical_json(list(schema.names))),
        )
        if pca_components is not None or pca_variance is not None:
            z = stats._normalise(np.where(a, x, 0.0), a)
            stats = stats._with_pca(z, pca_components, pca_variance)
        return stats

    def _with_pca(self, z: np.ndarray, n_components: int | None, variance: float | None) -> "FittedFeatureStats":
        m, d = z.shape
        mean = z.mean(axis=0)
        zc = z - mean
        cov = zc.T @ zc / max(m - 1, 1)
        w, v = np.linalg.eigh(cov)
        w, v = w[::-1], v[:, ::-1]
        w = np.maximum(w, 0.0)
        total = float(w.sum())
        ratio = w / total if total > 0.0 else np.zeros_like(w)
        max_k = min(d, m)
        if n_components is not None:
            if not 1 <= int(n_components) <= max_k:
                raise ValueError(f"pca_components must lie in [1, {max_k}].")
            k = int(n_components)
        else:
            if not 0.0 < float(variance) <= 1.0:
                raise ValueError("pca_variance must lie in (0, 1].")
            k = int(min(max_k, np.searchsorted(np.cumsum(ratio), float(variance) - 1e-12) + 1))
        comps = v[:, :k].T.copy()
        anchor = np.argmax(np.abs(comps), axis=1)
        flip = np.where(comps[np.arange(k), anchor] < 0.0, -1.0, 1.0)
        comps *= flip[:, None]  # deterministic sign: largest-magnitude loading is positive
        return FittedFeatureStats(
            schema_hash=self.schema_hash,
            method=self.method,
            loc=self.loc,
            scale=self.scale,
            n_available=self.n_available,
            clip=self.clip,
            n_fit=self.n_fit,
            fitted_on_hash=self.fitted_on_hash,
            pca_mean=mean,
            pca_components=comps,
            pca_explained_ratio=ratio[:k],
            feature_names_hash=self.feature_names_hash,
        )

    # -- transform --------------------------------------------------------------------------------------------------
    def _normalise(self, x: np.ndarray, a: np.ndarray) -> np.ndarray:
        z = np.clip((x - self.loc) / self.scale, -self.clip, self.clip)
        return np.where(a, z, 0.0)

    def check_schema(self, schema: FeatureSchema) -> None:
        if schema.schema_hash() != self.schema_hash:
            raise ValueError(
                "Feature schema mismatch: these statistics were fitted on schema "
                f"{self.schema_hash[:12]}, but the bank produces {schema.schema_hash()[:12]}."
            )

    def transform(self, values: np.ndarray, available: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Normalised float32 features ``[.., D']`` (0 where unavailable) and the availability mask ``[.., D]``."""

        x = np.asarray(values, dtype=np.float64)
        a = np.asarray(available, dtype=bool)
        if x.shape != a.shape or x.shape[-1] != self.input_dim:
            raise ValueError(f"Expected [..., {self.input_dim}] values and matching mask, got {x.shape} / {a.shape}.")
        a = a & np.isfinite(x)
        z = self._normalise(np.where(a, x, 0.0), a)
        if self.pca_components is not None:
            z = (z - self.pca_mean) @ self.pca_components.T
        return z.astype(np.float32), a

    # -- persistence ------------------------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Write ``<path>.npz`` (arrays) and ``<path>.json`` (metadata), each atomically."""

        npz_path, json_path = _stat_paths(path)
        arrays: dict[str, np.ndarray] = {
            "loc": self.loc,
            "scale": self.scale,
            "n_available": self.n_available,
        }
        if self.pca_components is not None:
            arrays.update(
                pca_mean=self.pca_mean, pca_components=self.pca_components, pca_explained_ratio=self.pca_explained_ratio
            )
        meta = {
            "format": "rss_hpe_feature_stats_v1",
            "schema_hash": self.schema_hash,
            "feature_names_hash": self.feature_names_hash,
            "method": self.method,
            "clip": self.clip,
            "n_fit": self.n_fit,
            "fitted_on_hash": self.fitted_on_hash,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "pca": self.pca_components is not None,
        }
        _atomic_write(npz_path, lambda h: np.savez(h, **arrays))
        _atomic_write(json_path, lambda h: h.write(json.dumps(meta, indent=2, sort_keys=True).encode("utf-8")))

    @classmethod
    def load(cls, path: str | Path, schema: FeatureSchema | None = None) -> "FittedFeatureStats":
        """Load saved statistics; a ``schema`` (if given) is checked with :meth:`check_schema`."""

        npz_path, json_path = _stat_paths(path)
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if meta.get("format") != "rss_hpe_feature_stats_v1":
            raise ValueError(f"Unrecognised feature-statistics format in {json_path}.")
        with np.load(npz_path, allow_pickle=False) as arrays:
            data = {k: arrays[k] for k in arrays.files}
        if int(meta["input_dim"]) != data["loc"].shape[0]:
            raise ValueError("Feature-statistics json/npz mismatch (input_dim); the pair was not written together.")
        stats = cls(
            schema_hash=meta["schema_hash"],
            method=meta["method"],
            loc=data["loc"],
            scale=data["scale"],
            n_available=data["n_available"],
            clip=meta["clip"],
            n_fit=meta["n_fit"],
            fitted_on_hash=meta["fitted_on_hash"],
            pca_mean=data.get("pca_mean"),
            pca_components=data.get("pca_components"),
            pca_explained_ratio=data.get("pca_explained_ratio"),
            feature_names_hash=meta.get("feature_names_hash", ""),
        )
        if schema is not None:
            stats.check_schema(schema)
        return stats
