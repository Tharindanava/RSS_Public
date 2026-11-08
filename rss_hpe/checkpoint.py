"""Atomic checkpoints, RNG-state capture and run provenance.

A checkpoint is written to a temporary file in the destination directory, flushed to disk and moved into place with
``os.replace``, so an interrupted run never leaves a partially written file under the final name. Checkpoints carry
everything needed to resume deterministically and to reject incompatible feature/action schemas at inference:
model/optimizer states, torch and NumPy RNG states, the training step, the action and feature schema hashes, the
frozen source-prior identity, loss-scale id, the resolved configuration and code/package versions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from typing import Any

import numpy as np
import torch

CHECKPOINT_VERSION = 1


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, corrupt or incompatible with the requested schemas."""


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:  # pragma: no cover - not supported on every filesystem
        pass


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=destination.parent, prefix=destination.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, destination)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    _fsync_dir(destination.parent)
    return destination


def atomic_write_text(path: str | Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, obj: Any, *, indent: int = 2) -> Path:
    return atomic_write_text(path, json.dumps(obj, indent=indent, sort_keys=True, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value)!r}")


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    import io

    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return atomic_write_bytes(path, buffer.getvalue())


def code_version(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Git commit (+ dirty flag over the HPE and legacy packages) and package version."""

    from rss_hpe import __version__

    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[1]

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        except Exception:  # noqa: BLE001
            return None

    status = git("status", "--porcelain", "--", "rss", "rss_hpe", "configs") or ""
    return {"rss_hpe": __version__, "git_head": git("rev-parse", "HEAD"), "dirty_files": len([l for l in status.splitlines() if l.strip()])}


def package_versions() -> dict[str, str]:
    import scipy

    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__}
    for name in ("pywt", "sklearn", "yaml", "pandas", "matplotlib"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "?"))
        except Exception:  # noqa: BLE001
            versions[name] = "missing"
    return versions


def rng_snapshot(torch_generator: torch.Generator | None, numpy_rngs: dict[str, np.random.Generator] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if torch_generator is not None:
        out["torch_generator"] = torch_generator.get_state()
    out["numpy"] = {name: rng.bit_generator.state for name, rng in (numpy_rngs or {}).items()}
    return out


def restore_rng(snapshot: dict[str, Any], torch_generator: torch.Generator | None, numpy_rngs: dict[str, np.random.Generator] | None = None) -> None:
    if torch_generator is not None and "torch_generator" in snapshot:
        torch_generator.set_state(snapshot["torch_generator"])
    for name, state in snapshot.get("numpy", {}).items():
        if numpy_rngs and name in numpy_rngs:
            numpy_rngs[name].bit_generator.state = state


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write ``payload`` (tensors, dicts, hashes) plus a JSON sidecar summarising the non-tensor metadata."""

    body = dict(payload)
    body["checkpoint_version"] = CHECKPOINT_VERSION
    body.setdefault("code_version", code_version())
    body.setdefault("package_versions", package_versions())
    destination = atomic_torch_save(body, path)
    meta = {k: v for k, v in body.items() if isinstance(v, (str, int, float, bool, list, dict, type(None))) and k not in {"model_state", "optimizer_state", "scorer_state"}}
    try:
        atomic_write_json(Path(str(destination) + ".meta.json"), meta)
    except TypeError:
        pass
    return destination


def load_checkpoint(
    path: str | Path,
    *,
    expect: dict[str, Any] | None = None,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint and reject incompatible schema hashes (``expect`` maps key -> required value)."""

    source = Path(path)
    if not source.is_file():
        raise CheckpointError(f"Checkpoint not found: {source}")
    try:
        body = torch.load(source, map_location=map_location, weights_only=False)
    except Exception as exc:  # noqa: BLE001
        raise CheckpointError(f"Checkpoint {source} is unreadable: {exc}") from exc
    if body.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise CheckpointError(f"Unsupported checkpoint version {body.get('checkpoint_version')!r}.")
    for key, required in (expect or {}).items():
        if body.get(key) != required:
            raise CheckpointError(f"Checkpoint {key} mismatch: found {body.get(key)!r}, required {required!r}.")
    return body
