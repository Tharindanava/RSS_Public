"""Controlled-misalignment sensitivity (protocol page 12, recommended; declared SECONDARY, computational only).

Reference body motion: the calibration bout's orientation-domain-SSA relative rotations expressed with the audited
nominal frame, Delta R_B := C_nom Delta R_S C_nom^T (i.e. C_nom is DEFINED as the truth for this test).
Injected mounting C* = E C_nom, E = rotation by m in {0, 5, 10, 20, 30} deg about body x, y, z and the fixed oblique
axis (1,1,1)/sqrt(3).  Synthetic sensor data Delta R_S* = C*^T Delta R_B C*; the full frozen RSS + assignment chain
(nominal C_nom as prior) is refitted and e_C = angle(C_hat C*^T) (eq. 9) reported against the no-correction value m.
Equivariance deviation = angle(C_hat(m) C*^T, C_hat(0) C_nom^T): 0 means RSS tracks the injected rotation exactly.
No IK / kinematic part (no compatible independent reference body orientations exist)."""

from __future__ import annotations

import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import assign, io_inhouse as io, orient, rot, rssfit
from .inventory import config
from .paths import MANIFESTS, REPO, RESULTS
from .register import BY_SID, c_nom

AXES = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1], "oblique": [1, 1, 1]}
MAGS = [0, 5, 10, 20, 30]
SENSORS = ["5.3", "3.2", "1.2", "8.3", "10.3", "8.2", "10.2", "8.1", "10.1"]


def _job(args):
    sess, sid, path, cycles, cfg = args
    import torch

    torch.set_num_threads(1)
    from .paths import activate

    activate()
    df = io.load(REPO / path)
    st = orient.process_sensor(df, sid, BY_SID[sid].device, cfg["ssa"])
    C = c_nom(sid)
    X = C @ st.c_ssa
    rows, chat0 = [], None
    conds = [("none", 0)] + [(a, m) for a in AXES for m in MAGS if m > 0]
    for ax, m in conds:
        E = np.eye(3) if m == 0 else rot.axis_angle_R(AXES[ax], np.radians(m))
        Xs = E.T @ X
        fits = rssfit.fit_restarts(Xs, cfg["rss"], int(cfg["rss"]["n_restarts"]), int(cfg["rss"]["restart_seed"]))
        b = rssfit.select(fits)
        A = np.asarray(fits[b]["A"])
        amps = assign.cycle_amplitudes(fits[b]["source_angles"], cycles) if cycles else None
        P = np.asarray(assign.choose(A, BY_SID[sid].body, amps, cfg["assignment"]["primary_rule"],
                                     float(cfg["assignment"]["admissible_max_deg"]))["P"])
        Ch = P @ A @ C
        Cstar = E @ C
        if m == 0:
            chat0 = Ch
        rows.append({"session_id": sess, "sid": sid, "axis": ax, "magnitude_deg": m,
                     "e_C_deg": float(rot.geodesic_deg(Ch, Cstar)), "nominal_error_deg": float(rot.geodesic_deg(C, Cstar)),
                     "equivariance_dev_deg": float(rot.geodesic_deg(Ch @ Cstar.T, chat0 @ C.T)),
                     "restart_spread_median_deg": float(np.median(rssfit.spread_deg(fits, b)))})
    return rows


def run(workers: int = 40) -> dict:
    cfg = config()
    split = pd.read_csv(MANIFESTS / "split_manifest.csv")
    sens = pd.read_csv(MANIFESTS / "sensor_inclusion.csv", dtype={"sid": str})
    evdf = pd.read_csv(MANIFESTS / "gait_events.csv")
    jobs = []
    for _, cal in split[split.role == "calibration"].iterrows():
        inc = set(sens[(sens.session_id == cal.session_id) & sens.included].sid)
        for sid in SENSORS:
            if sid not in inc:
                continue
            side = BY_SID[sid].side if BY_SID[sid].side in ("l", "r") else "l"
            e = evdf[(evdf.bout_id == cal.bout_id) & (evdf.side == side) & evdf.accepted]
            jobs.append((cal.session_id, sid, cal.path, list(zip(e.hs_start.astype(int), e.hs_end.astype(int))), cfg))
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_job, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                rows += f.result()
            except Exception:
                print(traceback.format_exc())
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "misalignment_sensitivity.csv", index=False)
    s = df.groupby(["magnitude_deg"]).agg(e_C_median=("e_C_deg", "median"), e_C_q1=("e_C_deg", lambda x: x.quantile(.25)),
                                          e_C_q3=("e_C_deg", lambda x: x.quantile(.75)),
                                          improved_frac=("e_C_deg", lambda x: float(np.mean(x < df.loc[x.index, "nominal_error_deg"]))),
                                          equiv_dev_median=("equivariance_dev_deg", "median"))
    s.to_csv(RESULTS / "misalignment_summary.csv")
    return {"jobs": len(jobs), "rows": len(df)}
