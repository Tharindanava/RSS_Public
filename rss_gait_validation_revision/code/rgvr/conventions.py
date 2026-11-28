"""Step 6: mounting-convention reconciliation with sign-definite, mostly gyro-based tests.

What the accelerometer alone cannot decide: the reading sign s and the direction of an axis along gravity enter only
as their product (README of the original, spec section 5.3).  Gyro-only tests that use well-established gait
kinematics CAN fix axis directions, and then the measured mean accelerometer direction fixes s.

T1 limb z (existing, original prepare stage): forward leg swing is rotation about +Z_body (subject's right) for
   both legs, so the sign of the dominant gyro-z peak gives the side +z points to.
T2 foot frame: the ankle hinge axis j_foot (Seel constraint, functional.py) has an arbitrary sign.  Its sign is fixed
   physically: with consistent signs the integrated relative rate  int(w_foot.j_foot - w_shank.j_shank) is the ankle
   angle (ROM ~ 30 deg); with the wrong sign it adds foot and shank rotation (ROM >> 60 deg).  j_shank's sign is
   fixed by T1.  The resulting 'right' (+Z) axis and the stance gravity give the foot's forward/up/right axes in
   native sensor coordinates under each accelerometer-sign hypothesis.
T3 pelvis 5.3 vertical axis: transverse pelvic rotation peaks with the ipsilateral hip flexed (right hemipelvis
   forward at right heel strike), so pelvic yaw about +Y_ground is in phase with (hip flexion R - hip flexion L).
   Yaw rate about native x is integrated; thigh flexion from thigh gyro z with the T1-verified z direction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from . import cache
from .paths import DIAG, ORIG_MANIFESTS, PROCESSED, activate, read_json, write_json

activate()
from rgv.register import ACCEL_SIGN, DRAWN, ADOPTED, c_nom  # noqa: E402


def _bp(x, lo=0.3, hi=4.0, fs=100.0):
    b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x, axis=0)


def _integ(rate_dps):
    return _bp(np.cumsum(_bp(rate_dps)) / 100.0)


def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def run() -> dict:
    fm = read_json(PROCESSED / "functional_matrices.json")
    split = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    sens = pd.read_csv(ORIG_MANIFESTS / "sensor_inclusion.csv", dtype={"sid": str})
    foot_rows, pel_rows = [], []
    for _, cal in split[split.role == "calibration"].iterrows():
        sess = cal.session_id
        S = fm["sessions"][sess]
        for side, foot, shanks in (("l", "8.1", ["8.3", "8.2"]), ("r", "10.1", ["10.3", "10.2"])):
            if foot not in S or "FA_HINGE" not in S[foot]:
                continue
            shank = next((s for s in shanks if s in S and "ankle_axis_in_tibia_sensor" in S[s]), None)
            if shank is None:
                continue
            gf = cache.load(cal.bout_id, foot)
            gs = cache.load(cal.bout_id, shank)
            jf = _unit(S[foot]["FA_HINGE"]["axis_sensor"])
            js = _unit(S[shank]["ankle_axis_in_tibia_sensor"])
            # orient j_shank to body +Z using the T1-verified nominal frame (C_nom z = +-Z, swing test passed)
            js = js * np.sign((c_nom(shank) @ js)[2])
            roms = {}
            for sg in (1.0, -1.0):
                rel = gf["gyro_dps"] @ (sg * jf) - gs["gyro_dps"] @ js
                ang = _integ(rel)
                roms[sg] = float(np.percentile(ang, 97.5) - np.percentile(ang, 2.5))
            sg = min(roms, key=roms.get)
            right = sg * jf                                   # body +Z in foot-sensor coords
            up_rev = _unit(np.asarray(S[foot]["FA_HINGE_G"]["stance_up_sensor"]))   # computed with ACCEL_SIGN=-1
            for hyp, up in (("reversed_sign(adopted)", up_rev), ("standard_sign", -up_rev)):
                u = _unit(up - (up @ right) * right)
                fwd = np.cross(u, right)
                M = np.vstack([fwd, u, right])                # rows: forward, up, right in sensor coords
                rec = {"session_id": sess, "foot": foot, "shank_used": shank, "hypothesis": hyp,
                       "ankle_ROM_sign_plus_deg": roms[1.0], "ankle_ROM_sign_minus_deg": roms[-1.0],
                       "rom_ratio_wrong_to_right": max(roms.values()) / min(roms.values()),
                       "up_vs_ML_angle_deg": float(np.degrees(np.arccos(np.clip(up @ right, -1, 1))))}
                for k, ax in enumerate("xyz"):
                    e = np.eye(3)[k]
                    rec[f"native_{ax}_fwd_up_right"] = np.round(M @ e, 2).tolist()
                side_sign = 1.0 if side == "r" else -1.0       # lateral = +Z on the right, -Z on the left
                rec["native_z_lateral_component"] = float(side_sign * right @ np.eye(3)[2])
                rec["native_z_up_component"] = float(u @ np.eye(3)[2])
                rec["native_x_forward_component"] = float(fwd @ np.eye(3)[0])
                rec["native_x_up_component"] = float(u @ np.eye(3)[0])
                foot_rows.append(rec)
        # ---- T3 pelvis
        if "5.3" in S:
            p = cache.load(cal.bout_id, "5.3")
            th = {}
            for side, sid in (("l", "3.2"), ("r", "1.2")):
                if sid not in S:
                    sid = {"l": "3.1", "r": "1.1"}[side]
                if sid not in S:
                    continue
                g = cache.load(cal.bout_id, sid)["gyro_dps"]
                zdir = np.sign(c_nom(sid)[2, 2])               # +1 if native z = +Z_body
                th[side] = _integ(zdir * g[:, 2])             # flexion-positive thigh angle
            if len(th) == 2:
                yaw_x = _integ(p["gyro_dps"][:, 0])           # rotation about native +x
                d = th["r"] - th["l"]
                r = float(np.corrcoef(yaw_x, d)[0, 1])
                lags = range(-30, 31)
                cc = [np.corrcoef(yaw_x[max(0, L):len(d) + min(0, L)], d[max(0, -L):len(d) - max(0, L)])[0, 1] for L in lags]
                Lb = list(lags)[int(np.argmax(np.abs(cc)))]
                pel_rows.append({"session_id": sess, "corr_yaw_about_native_x_vs_flexR_minus_flexL": r,
                                 "peak_abs_corr": float(cc[int(np.argmax(np.abs(cc)))]), "peak_lag_samples": Lb,
                                 "implied_native_x": "up" if r > 0 else "down",
                                 "mean_accel_along_x_sign": float(np.sign(np.mean(p["acc"][:, 0]))),
                                 "implied_accel_sign": None})
    foot = pd.DataFrame(foot_rows)
    pel = pd.DataFrame(pel_rows)
    for i, r in pel.iterrows():
        # reading along x has mean sign m; if x is up, a standard-sign sensor reads +g on x (m=+1)
        x_up = r.implied_native_x == "up"
        std = (r.mean_accel_along_x_sign > 0) == x_up
        pel.loc[i, "implied_accel_sign"] = "standard(+g on up axis)" if std else "reversed(reads gravity vector)"
    foot.to_csv(DIAG / "convention_foot_test.csv", index=False)
    pel.to_csv(DIAG / "convention_pelvis_test.csv", index=False)
    inc = sens[sens.swing_sign_expected.notna()]
    t1 = {"n_sensor_sessions": int(len(inc)), "n_swing_consistent_with_z_outward": int((inc.swing_sign_expected == inc.swing_sign_observed).sum())}
    fa = foot[foot.hypothesis == "reversed_sign(adopted)"]
    out = {
        "T1_limb_z_outward_swing_test": t1,
        "T2_foot": {"n": int(len(fa)), "rom_ratio_wrong_to_right_min": float(fa.rom_ratio_wrong_to_right.min()),
                    "native_z_lateral_component_median": float(fa.native_z_lateral_component.median()),
                    "native_z_up_component_median_reversed_sign": float(fa.native_z_up_component.median()),
                    "native_x_forward_component_median_reversed_sign": float(fa.native_x_forward_component.median()),
                    "native_x_up_component_median_reversed_sign": float(fa.native_x_up_component.median())},
        "T3_pelvis": pel.to_dict("records"),
        "register": {"ACCEL_SIGN": ACCEL_SIGN,
                     "drawn_limb_r_det": float(np.linalg.det(DRAWN["limb_r"])),
                     "adopted_torso_vs_drawn_deg": float(np.degrees(np.arccos((np.trace(ADOPTED['torso'].T @ DRAWN['torso']) - 1) / 2)))},
    }
    write_json(DIAG / "conventions.json", out)
    return out
