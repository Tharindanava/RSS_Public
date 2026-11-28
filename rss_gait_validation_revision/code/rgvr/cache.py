"""Per-bout, per-sensor processed streams, computed ONCE with the frozen original processing (rgv.orient.process_sensor,
identical config) and cached as .npz.  Every revised branch and diagnostic reads these, so all branches share the
same SSA output, gravity estimate and gyro data as the original experiment."""

from __future__ import annotations

import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .paths import ORIG_MANIFESTS, PROCESSED, REPO, activate, orig_config

activate()
from rgv import io_inhouse as io, orient  # noqa: E402
from rgv.register import BY_SID, IK_SENSORS  # noqa: E402

CACHE = PROCESSED / "cache"


def bouts() -> pd.DataFrame:
    split = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    return split[split.role.isin(["calibration", "evaluation"])].copy()


def session_sensors(session_id: str) -> list[str]:
    sens = pd.read_csv(ORIG_MANIFESTS / "sensor_inclusion.csv", dtype={"sid": str})
    return sens[(sens.session_id == session_id) & sens.included].sid.tolist()


def bout_sensors(b) -> list[str]:
    inc = session_sensors(b.session_id)
    valid = set(str(b.valid_ik_sensors).split(";"))
    return [s for s in inc if s in valid]


def path(bout_id: str, sid: str):
    return CACHE / bout_id / f"{sid}.npz"


def _job(args):
    bout_id, bpath, sid = args
    activate()
    cfg = orig_config()
    df = io.load(REPO / bpath)
    st = orient.process_sensor(df, sid, BY_SID[sid].device, cfg["ssa"])
    win = float(cfg["orientation"]["gravity_window_s"])
    up_ssa = orient.up_vector_at_start(st.q_ssa, st.acc, win)
    up_raw = orient.up_vector_at_start(st.q_p1, st.acc, win)
    p = path(bout_id, sid)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, q_p1=st.q_p1, q_ssa=st.q_ssa, c_ssa=st.c_ssa, c_raw=st.c_raw, acc=st.acc,
                        gyro_dps=st.gyro_dps, up_ssa=up_ssa, up_raw=up_raw)
    return bout_id, sid


def build(workers: int = 40) -> dict:
    jobs = []
    for _, b in bouts().iterrows():
        for sid in bout_sensors(b):
            if not path(b.bout_id, sid).exists():
                jobs.append((b.bout_id, b.path, sid))
    done, failed = 0, []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_job, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                f.result()
                done += 1
            except Exception:
                failed.append((futs[f], traceback.format_exc()[-400:]))
    return {"jobs": len(jobs), "done": done, "failed": failed}


def load(bout_id: str, sid: str) -> dict:
    with np.load(path(bout_id, sid)) as z:
        return {k: z[k] for k in z.files}
