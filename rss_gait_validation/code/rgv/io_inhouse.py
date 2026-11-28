"""In-house OrbiX recordings: discovery, path metadata, loading and per-sensor validity."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA_ROOT
from .register import SENSORS

FS = 100.0                 # Timestamp is a sample counter at 100 Hz (RMD mounting spec, confirmed_code)
GYRO_RANGE_DPS = 1000.0    # +-1000 dps (status.json, all sessions)
ACC_RANGE = 4 * 9.80665    # +-4 g
# Raw data folders are named after participants. The folder-name -> pseudonymous-ID map is kept with the (non-distributed)
# recordings, in DATA_ROOT/participants.json, e.g. {"<folder name>": "P01", ...}; only the IDs appear in this repository.
_PID_FILE = DATA_ROOT / "participants.json"
PARTICIPANT_ID: dict[str, str] = __import__("json").loads(_PID_FILE.read_text()) if _PID_FILE.exists() else {}


@dataclass
class Bout:
    path: Path
    participant: str
    pid: str
    terrain: str
    condition: str
    trial_folder: str
    date: str | None          # YYYY-MM-DD
    trial: int | None
    phase: int | None
    annotations: str

    @property
    def bout_id(self) -> str:
        ph = f"ph{self.phase:02d}" if self.phase is not None else "ph00"
        tr = f"T{self.trial:02d}" if self.trial is not None else "Txx"
        return f"{self.pid}_{self.date}_{tr}_{ph}"

    @property
    def session_id(self) -> str:
        return f"{self.pid}_{self.date}"


_DATE = re.compile(r"(\d{1,2})_(\d{1,2})_(\d{4})")


def _parse_date(folder: str) -> str | None:
    m = _DATE.search(folder)
    if not m:
        return None
    a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    # folder names use dd_mm_yyyy except one session written mm_dd_yyyy (10_16_2025); disambiguate by range
    day, month = (a, b) if b <= 12 else (b, a)
    return f"{y:04d}-{month:02d}-{day:02d}"


def parse_bout(path: Path) -> Bout:
    rel = path.relative_to(DATA_ROOT)
    parts = rel.parts
    participant, terrain, condition, trial_folder = parts[0], parts[1], parts[2], parts[3] if len(parts) > 4 else ""
    m = re.search(r"Trial_?(\d+)", trial_folder, re.I)
    trial = int(m.group(1)) if m else None
    ph = re.search(r"_Phase_(\d+)\.csv$", path.name)
    ann = "; ".join(re.findall(r"\[([^\]]*)\]", trial_folder))
    tail = re.sub(r"^.*Trial_?\d+_?", "", trial_folder)
    if tail and not tail.startswith("[") and tail not in ann:
        ann = "; ".join([x for x in (ann, tail.strip("_")) if x])
    return Bout(path, participant, PARTICIPANT_ID.get(participant, participant), terrain, condition, trial_folder,
                _parse_date(trial_folder), trial, int(ph.group(1)) if ph else None, ann)


def discover() -> list[Bout]:
    return [parse_bout(p) for p in sorted(DATA_ROOT.rglob("*.csv"))]


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    from rss.imu_input import _normalize_imu_column_names  # existing header normaliser (deviceN / OrbiX-Node-N)

    return _normalize_imu_column_names(df)


def sensor_arrays(df: pd.DataFrame, device: str) -> tuple[np.ndarray, np.ndarray] | None:
    cols = [f"{device}_{c}" for c in ("AX", "AY", "AZ", "GX", "GY", "GZ")]
    if not all(c in df.columns for c in cols):
        return None
    v = df[cols].to_numpy(dtype=float)
    return v[:, :3], v[:, 3:]


def sensor_validity(df: pd.DataFrame, device: str) -> dict:
    """Missing / zero / duplicated / saturated sample statistics for one IMU (no repair)."""

    arr = sensor_arrays(df, device)
    if arr is None:
        return {"present": False, "valid": False, "reason": "columns_absent"}
    acc, gyr = arr
    n = len(acc)
    nonfinite = int((~np.isfinite(np.hstack([acc, gyr]))).any(axis=1).sum())
    zero_rows = int((np.abs(np.hstack([acc, gyr])) == 0).all(axis=1).sum())
    stacked = np.hstack([acc, gyr])
    dup = int((np.abs(np.diff(stacked, axis=0)) == 0).all(axis=1).sum()) if n > 1 else 0
    gsat = int((np.abs(gyr) >= 0.995 * GYRO_RANGE_DPS).any(axis=1).sum())
    asat = int((np.abs(acc) >= 0.995 * ACC_RANGE).any(axis=1).sum())
    acc_norm = float(np.linalg.norm(np.nanmean(acc, axis=0))) if n and np.isfinite(acc).any() else float("nan")
    reasons = []
    if n == 0:
        reasons.append("empty")
    if nonfinite > 0.01 * max(n, 1):
        reasons.append("nonfinite>1%")
    if zero_rows > 0.01 * max(n, 1):
        reasons.append("zero_rows>1%")
    if dup > 0.20 * max(n, 1):
        reasons.append("duplicate_rows>20%")
    if not (5.0 <= acc_norm <= 15.0):
        reasons.append("acc_norm_implausible")
    return {"present": True, "valid": not reasons, "reason": ";".join(reasons), "n": n, "nonfinite_rows": nonfinite,
            "zero_rows": zero_rows, "duplicate_rows": dup, "gyro_saturated_rows": gsat, "acc_saturated_rows": asat,
            "acc_mean_norm": acc_norm, "duplicate_fraction": dup / max(n, 1)}


def timestamp_check(df: pd.DataFrame) -> dict:
    if "Timestamp" not in df.columns or len(df) < 2:
        return {"ts_monotonic": False, "ts_gaps": None, "ts_step_median": None}
    ts = df["Timestamp"].to_numpy(dtype=float)
    d = np.diff(ts)
    return {"ts_monotonic": bool(np.all(d > 0)), "ts_step_median": float(np.median(d)), "ts_step_max": float(np.max(d)),
            "ts_gaps": int(np.sum(d > 1.5 * np.median(d))), "ts_duplicates": int(np.sum(d == 0))}


ALL_DEVICES = [s.device for s in SENSORS]
