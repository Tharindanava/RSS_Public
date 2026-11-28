"""Paths, environment activation and small I/O helpers."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
CODE = PKG.parent
ROOT = CODE.parent  # rss_gait_validation/
REPO = ROOT.parent  # RSS repository root

DATA_ROOT = REPO / "Sample_Data" / "Inhouse_Gait_Dataset"
WBDS_ROOT = REPO / "Sample_Data" / "Public_Datasets" / (
    "A public dataset of overground and treadmill walking kinematics and kinetics in healthy individuals"
)
MODEL_GENERIC = REPO / "Sample_Data" / "Public_Datasets" / "OpenSense Gait Dataset" / "Subject01" / "model_Rajagopal2015_Generic.osim"
OPENSIM_PKG = REPO / "RSS_GS" / "_deps" / "RSS_OpenSense_Validation" / "env" / "opensim_pkg"

CONFIGS = ROOT / "configs"
MANIFESTS = ROOT / "manifests"
CHECKS = ROOT / "checks"
PROCESSED = ROOT / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
REPORT = ROOT / "report"
LOGS = ROOT / "logs"


def activate() -> None:
    """Make the repository ``rss`` package and the vendored OpenSim 4.6 wheel importable."""

    for p in (str(REPO), str(OPENSIM_PKG)):
        if p not in sys.path:
            sys.path.insert(0, p)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def code_hash() -> str:
    """Hash of every analysis module except reporting/figure code (used by the freeze guard)."""

    h = hashlib.sha256()
    for p in sorted(PKG.glob("*.py")):
        if p.name in {"figures.py", "report.py"}:
            continue
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def git_revision() -> dict:
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:  # pragma: no cover
            return None

    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "rss_package_dirty": bool(run("status", "--porcelain", "rss"))}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
        fh.write("\n")


def read_json(path: Path):
    with open(path) as fh:
        return json.load(fh)


def _json_default(o):
    import numpy as np

    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def software_versions() -> dict:
    activate()
    import numpy
    import pandas
    import scipy
    import torch

    out = {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
           "pandas": pandas.__version__, "torch": torch.__version__}
    try:
        import opensim

        out["opensim"] = opensim.GetVersionAndDate()
    except Exception as exc:  # pragma: no cover
        out["opensim"] = f"unavailable: {exc}"
    return out


os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
