"""Paths.  Nothing under rss_gait_validation/ or rss_gait_validation_revision/ is written by this package."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
CODE = PKG.parent
ROOT = CODE.parent                                  # rss_gait_validation_final/
REPO = ROOT.parent
ORIG = REPO / "rss_gait_validation"                 # frozen original (read-only)
REV = REPO / "rss_gait_validation_revision"         # revision (read-only: SSA cache, RSS_K matrices)
for p in (ORIG / "code", REV / "code"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rgv.paths import activate, read_json, sha256_file, write_json  # noqa: E402,F401

CONFIGS, MANIFESTS, PROCESSED = ROOT / "configs", ROOT / "manifests", ROOT / "processed"
RESULTS, FIGURES, REPORT, LOGS, DIAG = ROOT / "results", ROOT / "figures", ROOT / "report", ROOT / "logs", ROOT / "diagnostics"
ORIG_MANIFESTS, ORIG_RESULTS = ORIG / "manifests", ORIG / "results"
REV_DIAG, REV_PROCESSED = REV / "diagnostics", REV / "processed"


def config() -> dict:
    return read_json(CONFIGS / "final_config.json")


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
