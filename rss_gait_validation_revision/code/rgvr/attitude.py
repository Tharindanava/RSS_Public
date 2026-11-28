"""Step 4: attitude initialisation audit and the revised (mount-consistent) table construction.

Sensor attitude in OpenSim ground for a branch with heading-reference mounting C_ref:
    R_GS(t) = T(C_ref, u) C_ref dR_S(t),     T(C, u) = minimal rotation taking C u to +Y_ground,
where u = gravity 'up' in the sensor frame at t0 (5 s window, ACCEL_SIGN applied) and dR_S(t) the relative
(SSA) sensor rotation since t0.  T has a horizontal rotation axis, so the BODY implied by C_ref has zero twist
about vertical at t0 (zero heading) -- this is the only yaw assumption anywhere in the pipeline.
OpenSense with model offset C_model then tracks the body target
    R_GB(t) = R_GS(t) C_model^T = T(C_ref,u) C_ref dR_S(t) C_model^T.
Original branches:  P2: C_ref = C_model = C_nom      ->  T dR_nom(t)
                    P3: C_ref = C_nom, C_model = Chat ->  T(C_nom,u) dR_nom(t) R^T,   R = Chat C_nom^T (= P A)
                    P3h: C_ref = C_model = Chat       ->  T(Chat,u) R dR_nom(t) R^T
Every table is gravity-consistent (R_GB(t0) (C_model u) = +Y) whatever C_model is; P3 and P3h differ ONLY in the
body heading at t0: P3 inherits heading(T(C_nom,u) R^T) from the nominal mounting (generally nonzero), P3h resets
it to zero.  Neither is validated; relative segment headings are unobservable without magnetometers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import DIAG, ORIG_MANIFESTS, ORIG_PROCESSED, ORIG_RESULTS, activate, read_json, write_json
from . import cache

activate()
from rgv import rot  # noqa: E402
from rgv.register import BY_SID, c_nom, ik_label  # noqa: E402

EY = np.array([0.0, 1.0, 0.0])


def tilt(C: np.ndarray, up_S: np.ndarray) -> np.ndarray:
    return rot.minimal_rotation(C @ up_S, EY)


def heading_deg(R: np.ndarray) -> float:
    """Twist angle about ground +Y of R (decomposition R = S T_Y with S about a horizontal axis)."""

    q = rot.R_to_q(R)
    w, y = q[0], q[2]
    return float(np.degrees(2 * np.arctan2(y, w)))


def table(q_rel: np.ndarray, up_S: np.ndarray, C_ref: np.ndarray) -> np.ndarray:
    """(T,4) sensor attitude in ground with heading reference C_ref."""

    R0 = tilt(C_ref, up_S) @ C_ref
    return rot.qcontinuous(rot.R_to_q(R0 @ rot.q_to_R(q_rel)))


def read_orientation_sto(path) -> dict:
    with open(path) as fh:
        lines = fh.readlines()
    i = next(k for k, l in enumerate(lines) if l.strip().lower() == "endheader")
    labels = lines[i + 1].strip().split("\t")[1:]
    data = {lab: [] for lab in labels}
    for l in lines[i + 2:]:
        parts = l.strip().split("\t")
        if len(parts) < 2:
            continue
        for lab, s in zip(labels, parts[1:]):
            data[lab].append([float(x) for x in s.split(",")])
    return {k: np.asarray(v) for k, v in data.items()}


def model_offsets(osim_path, labels) -> dict:
    from rgv.opensense import frame_orientations_in_ground

    return frame_orientations_in_ground(osim_path, labels)  # default pose: body = ground, so this is C_model


def audit() -> dict:
    mats = read_json(ORIG_RESULTS / "rss_matrices.json")["sessions"]
    split = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    rows = []
    checked_models = {}
    for _, b in split[split.role == "evaluation"].iterrows():
        sids = cache.bout_sensors(b)
        bdir = ORIG_PROCESSED / b.session_id / b.bout_id
        sto = {n: read_orientation_sto(bdir / f"orientations_{n}.sto") for n in ("ssa", "ssa_h")}
        if b.session_id not in checked_models:
            labs = [ik_label(s) for s in sids]
            mdir = ORIG_PROCESSED / b.session_id / "models"
            checked_models[b.session_id] = {n: model_offsets(mdir / f"model_{n}.osim", labs) for n in ("nom", "chat")}
        mo = checked_models[b.session_id]
        for sid in sids:
            d = cache.load(b.bout_id, sid)
            u = d["up_ssa"]
            Cn = c_nom(sid)
            Ch = np.asarray(mats[b.session_id][sid]["ssa"]["C_hat_primary"])
            R = Ch @ Cn.T
            lab = ik_label(sid)
            t_ssa = table(d["q_ssa"], u, Cn)
            t_h = table(d["q_ssa"], u, Ch)
            rec = {"bout_id": b.bout_id, "session_id": b.session_id, "sid": sid, "body": BY_SID[sid].body,
                   "table_ssa_max_dev_vs_original_deg": float(np.max(rot.q_angle_deg(t_ssa, sto["ssa"][lab]))),
                   "table_ssah_max_dev_vs_original_deg": float(np.max(rot.q_angle_deg(t_h, sto["ssa_h"][lab]))),
                   "model_nom_offset_dev_deg": float(rot.geodesic_deg(mo["nom"][lab], Cn)),
                   "model_chat_offset_dev_deg": float(rot.geodesic_deg(mo["chat"][lab], Ch)),
                   "correction_angle_deg": float(rot.geodesic_deg(R))}
            R0s = rot.q_to_R(t_ssa[0])
            R0h = rot.q_to_R(t_h[0])
            rec["gravity_dev_ssa_deg"] = float(np.degrees(np.arccos(np.clip((R0s @ u) @ EY, -1, 1))))
            rec["gravity_dev_ssah_deg"] = float(np.degrees(np.arccos(np.clip((R0h @ u) @ EY, -1, 1))))
            # body targets at t0
            B2, B3, B3h = R0s @ Cn.T, R0s @ Ch.T, R0h @ Ch.T
            rec["heading_t0_P2_deg"] = heading_deg(B2)
            rec["heading_t0_P3_deg"] = heading_deg(B3)
            rec["heading_t0_P3h_deg"] = heading_deg(B3h)
            rec["body_up_consistency_P3_deg"] = float(np.degrees(np.arccos(np.clip((B3 @ (Ch @ u)) @ EY, -1, 1))))
            # algebraic identity of the P3 target, along the whole bout
            Rt = tilt(Cn, u)
            dRs = rot.q_to_R(d["q_ssa"])
            tgt_formula = np.einsum("ij,tjk,kl->til", Rt @ Cn, dRs, Cn.T @ R.T)
            tgt_tab = np.einsum("tij,jk->tik", rot.q_to_R(t_ssa), Ch.T)
            rec["P3_target_identity_max_dev_deg"] = float(np.max(rot.geodesic_deg(tgt_formula, tgt_tab)))
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(DIAG / "attitude_audit.csv", index=False)
    out = {k: float(df[k].abs().max()) for k in df.columns if k.endswith(("_dev_deg", "_deg")) and
           k.startswith(("table_", "model_", "gravity_", "body_up", "P3_target"))}
    out["heading_t0_abs_median_by_branch_deg"] = {b: float(df[f"heading_t0_{b}_deg"].abs().median()) for b in ("P2", "P3", "P3h")}
    out["heading_t0_abs_max_by_branch_deg"] = {b: float(df[f"heading_t0_{b}_deg"].abs().max()) for b in ("P2", "P3", "P3h")}
    hb = df.groupby(["session_id", "sid", "body"]).heading_t0_P3_deg.agg(["median", "std"]).reset_index()
    out["P3_heading_by_sensor"] = hb.round(2).to_dict("records")
    write_json(DIAG / "attitude_audit.json", out)
    return out


def relative_heading_vs_hip_rotation() -> pd.DataFrame:
    """Predicted hip-rotation offset from the P3 heading change (femur minus pelvis heading at t0, averaged over
    the femur's IMUs) vs the observed P3 - P2 change in hip_rotation mean over each bout's accepted cycles."""

    att = pd.read_csv(DIAG / "attitude_audit.csv", dtype={"sid": str})
    cm = pd.read_csv(ORIG_RESULTS / "cycle_metrics.csv")
    cm = cm[cm.valid & cm.coordinate.str.startswith("hip_rotation")]
    rows = []
    for (bout, side), g in cm.groupby(["bout_id", "side"]):
        a = att[att.bout_id == bout]
        pel = a[a.body == "pelvis"]
        fem = a[a.body == f"femur_{side}"]
        if pel.empty or fem.empty:
            continue
        dpsi = fem.heading_t0_P3_deg.mean() - pel.heading_t0_P3_deg.mean()
        sign = 1.0 if side == "r" else -1.0
        bias = g.groupby("branch").bias.mean()
        if not {"P2", "P3", "P3h"} <= set(bias.index):
            continue
        rows.append({"bout_id": bout, "side": side, "pred_offset_deg": sign * dpsi,
                     "obs_P3_minus_P2_deg": bias["P3"] - bias["P2"], "obs_P3h_minus_P2_deg": bias["P3h"] - bias["P2"]})
    df = pd.DataFrame(rows)
    df.to_csv(DIAG / "heading_vs_hip_rotation.csv", index=False)
    return df
