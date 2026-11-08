"""Dataset I/O: public observer files, private truth files, manifest and the integrity checker.

Layout under a dataset root::

    observer/<case_id>.npz   t, q_r, fs, rest_mask, rest_reference, meta_json   (PUBLIC information only)
    truth/<case_id>.npz      theta_s, a_true, q_r_clean, meta_json               (PRIVATE: simulator/evaluator only)
    manifest.json / manifest.csv

Manifest (``read_manifest(root)`` -> dict; ``manifest.csv`` repeats ``cases`` with ``MANIFEST_COLUMNS``)::

    dataset_id         sha256 of canonical {config, suites, generator_version}
    generator_version, schema_version, master_seed, labeling_mechanism ("axis_specific_prior")
    config             resolved SimulatorConfig.to_dict()
    suites             {suite: {n_parents, variants_per_parent, n_cases, parent_id_offset}}  suites: core/replication/ood
    counts             {cases, parents}
    package_versions   {python, numpy, scipy, platform, rss_hpe, schema, simulator}
    cases              one row per case, sorted by (suite, parent_id, variant_id); keys = MANIFEST_COLUMNS:
                       case_id ("p000012_v01"), parent_id, variant_id, split ("train"|"val"|"test"|suite name),
                       suite, regime, support, fs, n_samples, bias_protocol, observer_sha256, truth_sha256
    splits             {"train": [parent ids], "val": [...], "test": [...], ("replication": [...], "ood": [...])}

``regime``/``support``/``suite``/``split`` are sampler/evaluator metadata, never actor features.

``read_observer`` never opens a truth file and refuses observer files whose keys are not exactly the whitelist (or
whose metadata contains a non-public key). Content hashes are computed over the decoded arrays and the metadata string,
not over the zip bytes (npz embeds timestamps), so regenerating a case reproduces its hash. All writes are atomic
(temporary file in the same directory, ``fsync``, ``os.replace``).
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np

from rss_hpe import geometry as geo
from rss_hpe.records import PUBLIC_METADATA_KEYS, CaseTruth, ObserverRecord, canonical_json, sha256_hex
from rss_hpe.simulator.regimes import REGIMES
from rss_hpe.simulator.splits import SPLIT_NAMES, largest_remainder

OBSERVER_KEYS: frozenset[str] = frozenset({"t", "q_r", "fs", "rest_mask", "rest_reference", "meta_json"})
TRUTH_KEYS: frozenset[str] = frozenset({"theta_s", "a_true", "q_r_clean", "meta_json"})
# Names that must never appear in an observer file (as an npz key or a metadata key).
PRIVATE_KEYS: frozenset[str] = frozenset(
    {
        "theta_s", "a_true", "q_r_clean", "regime", "support", "family_labels", "bias0", "snr_db", "pearson_corr",
        "corruption", "sources", "plan", "master_seed", "parent_id", "variant_id", "suite", "split", "noise_rms",
    }
)
MANIFEST_COLUMNS: tuple[str, ...] = (
    "case_id", "parent_id", "variant_id", "split", "suite", "regime", "support", "fs", "n_samples", "bias_protocol",
    "observer_sha256", "truth_sha256",
)
ROUND_TRIP_TOL_RAD = 1e-10
_CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class DatasetError(ValueError):
    """Raised for malformed or inconsistent dataset files."""


def jsonable(value: Any) -> Any:
    """Recursively convert numpy types to JSON types; non-finite floats become ``None``."""

    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _check_case_id(case_id: str) -> str:
    if not isinstance(case_id, str) or not _CASE_ID.match(case_id):
        raise DatasetError(f"Invalid case id {case_id!r}.")
    return case_id


def _atomic_write_bytes(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_text(path: str | Path, text: str) -> None:
    _atomic_write_bytes(Path(path), lambda handle: handle.write(text.encode("utf-8")))


def observer_path(root: str | Path, case_id: str) -> Path:
    return Path(root) / "observer" / f"{_check_case_id(case_id)}.npz"


def truth_path(root: str | Path, case_id: str) -> Path:
    return Path(root) / "truth" / f"{_check_case_id(case_id)}.npz"


def truth_content_hash(theta_s: np.ndarray, a_true: np.ndarray, q_r_clean: np.ndarray, meta_json: str) -> str:
    return sha256_hex(
        np.ascontiguousarray(theta_s, dtype=np.float64).tobytes(),
        np.ascontiguousarray(a_true, dtype=np.float64).tobytes(),
        np.ascontiguousarray(q_r_clean, dtype=np.float64).tobytes(),
        meta_json,
    )


def write_case(root: str | Path, observer: ObserverRecord, truth: CaseTruth) -> dict[str, str]:
    """Atomically write ``observer/<case_id>.npz`` (public) and ``truth/<case_id>.npz`` (private).

    Returns ``{"observer_sha256", "truth_sha256"}`` (content hashes).
    """

    case_id = _check_case_id(observer.case_id)
    obs_meta = canonical_json(dict(observer.public_metadata))
    observer_arrays = {
        "t": np.asarray(observer.t, dtype=np.float64),
        "q_r": np.asarray(observer.q_r, dtype=np.float64),
        "fs": np.asarray(float(observer.fs), dtype=np.float64),
        "rest_mask": np.zeros(0, dtype=bool) if observer.rest_mask is None else np.asarray(observer.rest_mask, dtype=bool),
        "rest_reference": np.zeros(0) if observer.rest_reference is None else np.asarray(observer.rest_reference, dtype=np.float64),
        "meta_json": np.asarray(obs_meta),
    }
    truth_meta = canonical_json(jsonable(dict(truth.private_metadata)))
    truth_arrays = {
        "theta_s": np.asarray(truth.theta_s, dtype=np.float64),
        "a_true": np.asarray(truth.a_true, dtype=np.float64),
        "q_r_clean": np.asarray(truth.q_r_clean, dtype=np.float64),
        "meta_json": np.asarray(truth_meta),
    }
    _atomic_write_bytes(truth_path(root, case_id), lambda handle: np.savez_compressed(handle, **truth_arrays))
    _atomic_write_bytes(observer_path(root, case_id), lambda handle: np.savez_compressed(handle, **observer_arrays))
    return {
        "observer_sha256": observer.content_hash(),
        "truth_sha256": truth_content_hash(truth.theta_s, truth.a_true, truth.q_r_clean, truth_meta),
    }


def _resolve(path_or_root: str | Path, kind: str, case_id: str | None) -> tuple[Path, str]:
    path = Path(path_or_root)
    if path.is_file():
        return path, path.stem
    if case_id is None:
        raise DatasetError("case_id is required when a dataset root directory is given.")
    return path / kind / f"{_check_case_id(case_id)}.npz", case_id


def read_observer(path_or_root: str | Path, case_id: str | None = None) -> ObserverRecord:
    """Read a public observer record (from a root + case id, or directly from an observer file). Never opens truth."""

    path, cid = _resolve(path_or_root, "observer", case_id)
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        if keys != OBSERVER_KEYS:
            raise DatasetError(f"{path.name}: observer keys {sorted(keys)} differ from the public whitelist.")
        meta = json.loads(str(archive["meta_json"]))
        t, q, fs = archive["t"], archive["q_r"], float(archive["fs"])
        mask, ref = archive["rest_mask"], archive["rest_reference"]
    if not isinstance(meta, dict) or set(meta) - PUBLIC_METADATA_KEYS:
        raise DatasetError(f"{path.name}: non-public metadata keys {sorted(set(meta) - PUBLIC_METADATA_KEYS)}.")
    return ObserverRecord(
        case_id=cid,
        t=t,
        q_r=q,
        fs=fs,
        public_metadata=meta,
        rest_mask=mask if mask.size else None,
        rest_reference=ref if ref.size else None,
    )


def read_truth(path_or_root: str | Path, case_id: str | None = None) -> CaseTruth:
    path, _ = _resolve(path_or_root, "truth", case_id)
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        if keys != TRUTH_KEYS:
            raise DatasetError(f"{path.name}: truth keys {sorted(keys)} differ from {sorted(TRUTH_KEYS)}.")
        theta, a_true, q_clean = archive["theta_s"], archive["a_true"], archive["q_r_clean"]
        meta = json.loads(str(archive["meta_json"]))
    return CaseTruth(theta_s=theta, a_true=a_true, q_r_clean=q_clean, private_metadata=meta)


def _truth_hash_from_file(path: Path) -> str:
    with np.load(path, allow_pickle=False) as archive:
        return truth_content_hash(archive["theta_s"], archive["a_true"], archive["q_r_clean"], str(archive["meta_json"]))


def case_file_hashes(root: str | Path, case_id: str) -> dict[str, str]:
    """Recompute both content hashes from the files on disk (raises ``DatasetError``/``OSError`` if unreadable)."""

    return {
        "observer_sha256": read_observer(root, case_id).content_hash(),
        "truth_sha256": _truth_hash_from_file(truth_path(root, case_id)),
    }


def read_manifest(root: str | Path) -> dict[str, Any]:
    path = Path(root) / "manifest.json"
    if not path.is_file():
        raise DatasetError(f"No manifest.json under {Path(root)}.")
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(root: str | Path, manifest: Mapping[str, Any]) -> None:
    """Atomically write ``manifest.json`` and ``manifest.csv`` (one CSV line per case row, ``MANIFEST_COLUMNS``)."""

    root = Path(root)
    atomic_write_text(root / "manifest.json", json.dumps(manifest, sort_keys=True, indent=1, allow_nan=False))
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(MANIFEST_COLUMNS)
    writer.writerows([[row.get(column, "") for column in MANIFEST_COLUMNS] for row in manifest["cases"]])
    atomic_write_text(root / "manifest.csv", stream.getvalue())


# --------------------------------------------------------------------------------------------------------------------
# integrity checker
# --------------------------------------------------------------------------------------------------------------------
def _check(ok: bool, **details: Any) -> dict[str, Any]:
    return {"ok": bool(ok), "details": details}


def _coverage(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    parents: dict[tuple[str, str, str], set[int]] = {}
    by_support: dict[tuple[str, str], set[int]] = {}
    for row in rows:
        split, regime = str(row["split"]), str(row["regime"])
        parents.setdefault((split, regime, str(row["support"])), set()).add(int(row["parent_id"]))
        by_support.setdefault((split, str(row["support"])), set()).add(int(row["parent_id"]))
    by_regime_table: dict[str, dict[str, int]] = {}
    for (split, regime, _support), members in parents.items():
        by_regime_table.setdefault(split, {})[regime] = by_regime_table.get(split, {}).get(regime, 0) + len(members)
    support_table: dict[str, dict[str, int]] = {}
    for (split, support), members in by_support.items():
        support_table.setdefault(split, {})[support] = len(members)
    return {"parents_by_regime": by_regime_table, "parents_by_support": support_table}


def check_dataset(root: str | Path, *, deep: bool = True, raise_on_failure: bool = False) -> dict[str, Any]:
    """Verify a generated dataset. Returns ``{"ok", "checks": {name: {"ok", "details"}}, "coverage", ...}``.

    ``deep=True`` decodes every file (hashes, unit norms, SO(3), clean known-frame round trip, rest identity);
    ``deep=False`` only checks existence, keys, manifest consistency and splits.
    """

    root = Path(root)
    checks: dict[str, dict[str, Any]] = {}
    try:
        manifest = read_manifest(root)
    except (DatasetError, json.JSONDecodeError) as exc:
        checks["manifest_present"] = _check(False, error=str(exc))
        return _finish({"ok": False, "root": str(root), "deep": deep, "n_cases": 0, "checks": checks, "coverage": {}}, raise_on_failure)
    checks["manifest_present"] = _check(True, dataset_id=manifest.get("dataset_id"))
    rows: list[dict[str, Any]] = list(manifest.get("cases", []))

    ids = [str(r.get("case_id")) for r in rows]
    canonical = all(re.match(r"^(p\d{6,}_v\d{2,})$", cid) for cid in ids)
    id_ok = canonical and len(set(ids)) == len(ids)
    for row in rows:
        id_ok = id_ok and str(row["case_id"]) == f"p{int(row['parent_id']):06d}_v{int(row['variant_id']):02d}"
    checks["case_ids"] = _check(id_ok, n_cases=len(rows), duplicates=len(ids) - len(set(ids)))

    missing = [cid for cid in ids if not (observer_path(root, cid).is_file() and truth_path(root, cid).is_file())]
    checks["files_exist"] = _check(not missing, missing=missing[:20], n_missing=len(missing))

    _check_splits(checks, manifest, rows)

    # --- per-case file checks ---
    bad_keys: list[str] = []
    leaks: list[str] = []
    hash_bad: list[str] = []
    norm_bad: list[str] = []
    so3_bad: list[str] = []
    roundtrip_bad: list[str] = []
    meta_bad: list[str] = []
    rest_bad: list[str] = []
    nonfinite: list[str] = []
    worst_round_trip = 0.0
    n_rest = 0
    for row in rows:
        cid = str(row["case_id"])
        if cid in missing:
            continue
        try:
            with np.load(observer_path(root, cid), allow_pickle=False) as archive:
                keys = set(archive.files)
                meta_keys = set(json.loads(str(archive["meta_json"]))) if "meta_json" in keys else set()
        except Exception:  # noqa: BLE001 - unreadable file is a failed check, not a crash
            bad_keys.append(cid)
            continue
        if keys != OBSERVER_KEYS or (meta_keys - PUBLIC_METADATA_KEYS):
            bad_keys.append(cid)
        if keys & PRIVATE_KEYS or meta_keys & PRIVATE_KEYS:
            leaks.append(cid)
        if not deep:
            continue
        try:
            observer = read_observer(root, cid)
            truth = read_truth(root, cid)
            observer_hash = observer.content_hash()
            with np.load(truth_path(root, cid), allow_pickle=False) as archive:
                truth_hash = truth_content_hash(archive["theta_s"], archive["a_true"], archive["q_r_clean"], str(archive["meta_json"]))
        except Exception:  # noqa: BLE001
            hash_bad.append(cid)
            continue
        if observer_hash != row.get("observer_sha256") or truth_hash != row.get("truth_sha256"):
            hash_bad.append(cid)
        finite = all(np.isfinite(a).all() for a in (observer.q_r, observer.t, truth.theta_s, truth.a_true, truth.q_r_clean))
        if not finite:
            nonfinite.append(cid)
            continue
        if not (
            np.allclose(np.linalg.norm(observer.q_r, axis=1), 1.0, atol=1e-9)
            and np.allclose(np.linalg.norm(truth.q_r_clean, axis=1), 1.0, atol=1e-9)
        ):
            norm_bad.append(cid)
        try:
            geo.require_so3(truth.a_true, atol=1e-9)
        except geo.GeometryError:
            so3_bad.append(cid)
            continue
        recomposed = geo.mix_source_quat(geo.angles_to_quat(truth.theta_s), truth.a_true)
        error = float(np.max(geo.quat_distance(recomposed, truth.q_r_clean)))
        worst_round_trip = max(worst_round_trip, error)
        if error >= ROUND_TRIP_TOL_RAD:
            roundtrip_bad.append(cid)
        if int(row["n_samples"]) != observer.n_samples or abs(float(row["fs"]) - observer.fs) > 1e-9:
            meta_bad.append(cid)
        if observer.bias_protocol != row.get("bias_protocol"):
            meta_bad.append(cid)
        if observer.bias_protocol == "known_rest":
            n_rest += 1
            identity = np.zeros((1, 4))
            identity[0, 0] = 1.0
            ok_rest = (
                observer.has_known_rest
                and bool(observer.public_metadata.get("has_rest_reference"))
                and np.allclose(observer.rest_reference, identity[0])
                and float(np.max(geo.quat_distance(truth.q_r_clean[observer.rest_mask], np.repeat(identity, int(observer.rest_mask.sum()), 0)))) < 1e-12
            )
            if not ok_rest:
                rest_bad.append(cid)
        elif observer.rest_mask is not None or observer.rest_reference is not None:
            rest_bad.append(cid)

    checks["observer_whitelist"] = _check(not bad_keys, offenders=bad_keys[:20], allowed_keys=sorted(OBSERVER_KEYS))
    checks["no_truth_in_observer"] = _check(not leaks, offenders=leaks[:20])
    if deep:
        checks["hashes_match"] = _check(not hash_bad, offenders=hash_bad[:20], n_bad=len(hash_bad))
        checks["finite_values"] = _check(not nonfinite, offenders=nonfinite[:20])
        checks["unit_norms"] = _check(not norm_bad, offenders=norm_bad[:20])
        checks["a_true_proper_orthogonal"] = _check(not so3_bad, offenders=so3_bad[:20])
        checks["clean_known_frame_round_trip"] = _check(
            not roundtrip_bad, offenders=roundtrip_bad[:20], max_error_rad=worst_round_trip, tolerance_rad=ROUND_TRIP_TOL_RAD
        )
        checks["manifest_matches_files"] = _check(not meta_bad, offenders=meta_bad[:20])
        checks["known_rest_protocol"] = _check(not rest_bad, offenders=rest_bad[:20], n_known_rest=n_rest)

    support_ok = all(REGIMES.get(str(r["regime"])) is not None and REGIMES[str(r["regime"])].support == r["support"] for r in rows)
    coverage = _coverage(rows)
    core_splits = {s for s in coverage["parents_by_regime"] if s in SPLIT_NAMES}
    has_core = any(str(r["suite"]) == "core" for r in rows)
    coverage_ok = support_ok and (not has_core or core_splits == set(SPLIT_NAMES))
    checks["support_regime_coverage"] = _check(coverage_ok, support_labels_consistent=support_ok, **coverage)

    report = {
        "ok": all(c["ok"] for c in checks.values()),
        "root": str(root),
        "deep": deep,
        "n_cases": len(rows),
        "dataset_id": manifest.get("dataset_id"),
        "checks": checks,
        "coverage": coverage,
    }
    return _finish(report, raise_on_failure)


def _check_splits(checks: dict[str, dict[str, Any]], manifest: Mapping[str, Any], rows: list[dict[str, Any]]) -> None:
    splits: Mapping[str, list[int]] = manifest.get("splits", {})
    membership: dict[int, list[str]] = {}
    for name, parents in splits.items():
        for parent in parents:
            membership.setdefault(int(parent), []).append(str(name))
    row_parents = {int(r["parent_id"]): str(r["suite"]) for r in rows}
    problems: list[str] = []
    for parent, suite in row_parents.items():
        names = membership.get(parent, [])
        if len(names) != 1:
            problems.append(f"parent {parent} appears in {len(names)} splits {names}")
            continue
        expected_pool = set(SPLIT_NAMES) if suite == "core" else {suite}
        if names[0] not in expected_pool:
            problems.append(f"parent {parent} of suite {suite} is in split {names[0]}")
    for row in rows:
        names = membership.get(int(row["parent_id"]), [])
        if names and str(row["split"]) != names[0]:
            problems.append(f"case {row['case_id']} labelled {row['split']} but its parent is in {names[0]}")
    for parent in membership:
        if parent not in row_parents:
            problems.append(f"split lists parent {parent} that has no case")
    checks["parents_in_exactly_one_split"] = _check(not problems, problems=problems[:20], n_problems=len(problems))

    config = manifest.get("config", {})
    fractions = tuple(config.get("split_fractions", (0.7, 0.15, 0.15)))
    core_rows = [r for r in rows if str(r["suite"]) == "core"]
    parents_by_split = {name: {int(r["parent_id"]) for r in core_rows if r["split"] == name} for name in SPLIT_NAMES}
    n_parents = len({int(r["parent_id"]) for r in core_rows})
    if n_parents:
        target = np.asarray(fractions) * n_parents
        counts = np.asarray([len(parents_by_split[name]) for name in SPLIT_NAMES])
        fraction_ok = bool(np.all(np.abs(counts - target) < 1.0 + 1e-9))
        regimes: dict[str, set[int]] = {}
        for r in core_rows:
            regimes.setdefault(str(r["regime"]), set()).add(int(r["parent_id"]))
        strat_bad = []
        for regime, members in sorted(regimes.items()):
            quota = np.asarray(fractions) * len(members)
            got = np.asarray([len(members & parents_by_split[name]) for name in SPLIT_NAMES])
            if np.any(np.abs(got - quota) >= 1.0 + 1e-9):
                strat_bad.append(regime)
        checks["split_fractions"] = _check(
            fraction_ok,
            counts=dict(zip(SPLIT_NAMES, counts.tolist())),
            expected=dict(zip(SPLIT_NAMES, largest_remainder(n_parents, fractions))),
            n_parents=n_parents,
        )
        checks["split_stratified_by_regime"] = _check(not strat_bad, offenders=strat_bad)
    else:
        checks["split_fractions"] = _check(True, note="no core suite")
        checks["split_stratified_by_regime"] = _check(True, note="no core suite")


def _finish(report: dict[str, Any], raise_on_failure_flag: bool) -> dict[str, Any]:
    report["failures"] = [name for name, check in report["checks"].items() if not check["ok"]]
    if raise_on_failure_flag:
        raise_on_failure(report)
    return report


def raise_on_failure(report: Mapping[str, Any]) -> None:
    """Raise :class:`DatasetError` naming every failed check of a :func:`check_dataset` report."""

    failed = [name for name, check in report["checks"].items() if not check["ok"]]
    if failed:
        raise DatasetError(f"Dataset check failed: {failed}")
