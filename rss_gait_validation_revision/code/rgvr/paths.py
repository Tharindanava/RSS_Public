"""Paths for the revision.  The frozen original experiment (rss_gait_validation/) is imported read-only as `rgv`;
nothing under it is written by this package."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
CODE = PKG.parent
ROOT = CODE.parent                      # rss_gait_validation_revision/
REPO = ROOT.parent                      # RSS repository root
ORIG = REPO / "rss_gait_validation"     # frozen original experiment (read-only)
ORIG_CODE = ORIG / "code"

if str(ORIG_CODE) not in sys.path:
    sys.path.insert(0, str(ORIG_CODE))

from rgv.paths import activate, write_json, read_json, sha256_file  # noqa: E402  (re-export)

CONFIGS = ROOT / "configs"
MANIFESTS = ROOT / "manifests"
DIAG = ROOT / "diagnostics"
PROCESSED = ROOT / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
REPORT = ROOT / "report"
LOGS = ROOT / "logs"

ORIG_MANIFESTS = ORIG / "manifests"
ORIG_RESULTS = ORIG / "results"
ORIG_PROCESSED = ORIG / "processed"

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")


def config() -> dict:
    return read_json(CONFIGS / "revision_config.json")


def orig_config() -> dict:
    return read_json(ORIG / "configs" / "frozen_config.json")


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(PKG.glob("*.py")):
        if p.name in {"figures.py", "report.py", "cli.py", "__main__.py"}:
            continue
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def save_csv(df, name: str, where: Path = None) -> Path:
    where = where or DIAG
    where.mkdir(parents=True, exist_ok=True)
    p = where / name
    df.to_csv(p, index=False)
    return p
