"""Step 5: functional-axis alternatives to the RSS permutation assignment (IMU-only, calibration bout only).

All methods return, per sensor, an axis estimate expressed in NOMINAL-body coordinates (C_nom j_S) and a
corrected mounting C = Rmin C_nom, where Rmin is the minimal rotation taking that axis onto the MODEL joint axis
of the body (extracted numerically from the OpenSim model, model_axes()).  The rotation about the axis (twist)
therefore stays at its nominal value: no information about it is invented.  The pelvis stays at C_nom.

Methods
  FA_PCA      principal axis of the sensor's own angular velocity (absolute motion; straw-man comparator)
  FA_HINGE    hinge-joint axis identified from PARENT-CHILD gyro pairs (Seel et al. 2012 constraint
              |w_p x j_p| = |w_c x j_c|); femur and tibia use the knee axis, calcn uses the ankle axis
  FA_HINGE_G  as FA_HINGE, but the calcn's remaining twist is fixed by flat-foot-stance gravity (level walking:
              calcn +Y vertical during quiet stance samples; TRIAD with gravity primary, ankle axis secondary)
  RSS_FA      RSS source axis (selected restart) nearest the model joint axis, then the same minimal rotation
  RSS_FA_AMP  RSS source axis with the largest calibration-cycle amplitude (the original rule's choice of
              source), minimal rotation instead of snapping a signed permutation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import cache
from .paths import DIAG, ORIG_MANIFESTS, ORIG_PROCESSED, PROCESSED, activate, read_json, write_json

activate()
from rgv import rot  # noqa: E402
from rgv.register import BY_SID, c_nom  # noqa: E402

KNEE_RANGE_DEG = np.arange(0.0, 61.0, 5.0)
LOWPASS_HZ = 5.0  # declared: duplicate IMUs are not rigid above ~5 Hz (soft-tissue wobble, diagnostics/duplicates)


def lowpass(g: np.ndarray, fc: float = LOWPASS_HZ, fs: float = 100.0) -> np.ndarray:
    from scipy.signal import butter, filtfilt

    b, a = butter(4, fc / (fs / 2))
    return filtfilt(b, a, np.asarray(g, float), axis=0)  # gait range used to average the walker-knee axis
JOINT_OF_BODY = {"femur": "knee", "tibia": "knee", "calcn": "ankle"}
METHODS = ["FA_PCA", "FA_HINGE", "FA_HINGE_G", "RSS_FA", "RSS_FA_AMP"]


# ------------------------------------------------------------------------------------------- model axes
def model_axes() -> dict:
    """Joint axes in body coordinates from the OpenSim model: knee axis averaged over KNEE_RANGE_DEG (it moves
    ~13 deg with flexion in the walker knee), ankle axis (fixed pin)."""

    from .model_audit import _model, _R, _set

    osim, m, s = _model()
    bs = m.getBodySet()
    out = {}
    for side in ("l", "r"):
        for joint, (pb, cb, coord, grid) in {"knee": (f"femur_{side}", f"tibia_{side}", f"knee_angle_{side}", KNEE_RANGE_DEG),
                                              "ankle": (f"tibia_{side}", f"calcn_{side}", f"ankle_angle_{side}", [0.0])}.items():
            ap, ac = [], []
            for g in grid:
                _set(m, s, {coord: g})
                rel0 = _R(bs.get(pb), s).T @ _R(bs.get(cb), s)
                _set(m, s, {coord: g + 2.0})
                rel1 = _R(bs.get(pb), s).T @ _R(bs.get(cb), s)
                rv = rot.R_to_rotvec(rel1 @ rel0.T)
                a = rv / np.linalg.norm(rv)
                ap.append(a)
                ac.append(rel0.T @ a)
            # express the child-side axis in the child frame at the grid pose; average directions
            out[f"{joint}_{side}_in_parent"] = _unit(np.mean(ap, axis=0))
            out[f"{joint}_{side}_in_child"] = _unit(np.mean(ac, axis=0))
    return out


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def model_axis_for(body: str, axes: dict) -> np.ndarray:
    kind, side = body.split("_")
    if kind == "femur":
        return axes[f"knee_{side}_in_parent"]
    if kind == "tibia":
        return axes[f"knee_{side}_in_child"]
    if kind == "calcn":
        return axes[f"ankle_{side}_in_child"]
    raise KeyError(body)


def ankle_axis_in_tibia(side: str, axes: dict) -> np.ndarray:
    return axes[f"ankle_{side}_in_parent"]


# ------------------------------------------------------------------------------------------ estimators
def _sph(a):
    return np.array([np.cos(a[0]) * np.cos(a[1]), np.cos(a[0]) * np.sin(a[1]), np.sin(a[0])])


def _ang(v):
    v = _unit(v)
    return np.array([np.arcsin(np.clip(v[2], -1, 1)), np.arctan2(v[1], v[0])])


def hinge(g_parent_dps: np.ndarray, g_child_dps: np.ndarray, jp0: np.ndarray, jc0: np.ndarray,
          min_rate_dps: float = 20.0, n_starts: int = 8, seed: int = 0) -> dict:
    """Seel et al. (2012) hinge-axis identification from two gyroscopes (each in its own sensor frame).
    Returns unit axes (sensor coords) sign-aligned with the nominal guesses jp0 / jc0."""

    wp, wc = np.radians(lowpass(g_parent_dps)), np.radians(lowpass(g_child_dps))
    sel = (np.linalg.norm(wp, axis=1) > np.radians(min_rate_dps)) | (np.linalg.norm(wc, axis=1) > np.radians(min_rate_dps))
    wp, wc = wp[sel][::2], wc[sel][::2]

    def res(x):
        return np.linalg.norm(np.cross(wp, _sph(x[:2])), axis=1) - np.linalg.norm(np.cross(wc, _sph(x[2:])), axis=1)

    rng = np.random.default_rng(seed)
    starts = [np.r_[_ang(jp0), _ang(jc0)]] + [np.r_[_ang(rng.standard_normal(3)), _ang(rng.standard_normal(3))] for _ in range(n_starts)]
    best = None
    sols = []
    for x0 in starts:
        r = least_squares(res, x0, method="lm")
        rms = float(np.sqrt(np.mean(r.fun ** 2)))
        jp, jc = _sph(r.x[:2]), _sph(r.x[2:])
        jp, jc = jp * np.sign(jp @ jp0 or 1.0), jc * np.sign(jc @ jc0 or 1.0)
        sols.append((rms, jp, jc))
        if best is None or rms < best[0]:
            best = (rms, jp, jc)
    # solution multiplicity: other starts within 1 % cost that land > 10 deg away
    alt = [s for s in sols if s[0] <= best[0] * 1.01 and
           (np.degrees(np.arccos(np.clip(abs(s[1] @ best[1]), -1, 1))) > 10 or np.degrees(np.arccos(np.clip(abs(s[2] @ best[2]), -1, 1))) > 10)]
    # residual relative to the perpendicular rate magnitude (scale-free quality)
    scale = float(np.sqrt(np.mean(np.linalg.norm(np.cross(wp, best[1]), axis=1) ** 2)))
    return {"j_parent": best[1], "j_child": best[2], "rms_rad_s": best[0], "rel_rms": best[0] / max(scale, 1e-9),
            "n_samples": int(len(wp)), "n_alt_solutions": len(alt)}


def pca_axis(g_dps: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, float]:
    w = np.radians(lowpass(g_dps))
    M = w.T @ w / len(w)
    ev, V = np.linalg.eigh(M)
    j = V[:, -1]
    return j * np.sign(j @ ref or 1.0), float(ev[-1] / ev.sum())


def triad(b1, b2, s1, s2) -> np.ndarray:
    """Rotation C (sensor -> body) with C s1 = b1 exactly and C s2 as close to b2 as possible."""

    def frame(a, b):
        t1 = _unit(a)
        t2 = _unit(np.cross(a, b))
        return np.column_stack([t1, t2, np.cross(t1, t2)])

    return frame(b1, b2) @ frame(s1, s2).T


def min_corr(C_nom: np.ndarray, axis_nom_body: np.ndarray, model_axis: np.ndarray) -> np.ndarray:
    a = _unit(axis_nom_body)
    a = a * np.sign(a @ model_axis or 1.0)
    return rot.minimal_rotation(a, model_axis) @ C_nom


# ----------------------------------------------------------------------------------------- calibration
def calibrate() -> dict:
    axes = model_axes()
    split = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    out = {"model_axes": {k: v.tolist() for k, v in axes.items()}, "sessions": {}}
    rows = []
    for _, cal in split[split.role == "calibration"].iterrows():
        sess = cal.session_id
        sids = cache.session_sensors(sess)
        data = {sid: cache.load(cal.bout_id, sid) for sid in sids if cache.path(cal.bout_id, sid).exists()}
        S = {}
        # --- hinge pairs (all parent/child IMU combinations)
        hinge_est: dict[str, list] = {sid: [] for sid in data}
        hinge_rows = []
        for side in ("l", "r"):
            for joint, pk, ck in (("knee", "femur", "tibia"), ("ankle", "tibia", "calcn")):
                ps = [s for s in data if BY_SID[s].body == f"{pk}_{side}"]
                cs = [s for s in data if BY_SID[s].body == f"{ck}_{side}"]
                for sp in ps:
                    for sc in cs:
                        mp = axes[f"{joint}_{side}_in_parent"]
                        mc = axes[f"{joint}_{side}_in_child"]
                        jp0, jc0 = c_nom(sp).T @ mp, c_nom(sc).T @ mc
                        h = hinge(data[sp]["gyro_dps"], data[sc]["gyro_dps"], jp0, jc0)
                        hinge_rows.append({"session_id": sess, "joint": f"{joint}_{side}", "parent_sid": sp, "child_sid": sc,
                                           "j_parent_sensor": h["j_parent"].round(4).tolist(), "j_child_sensor": h["j_child"].round(4).tolist(),
                                           "parent_axis_vs_nominal_deg": float(np.degrees(np.arccos(np.clip(h["j_parent"] @ jp0, -1, 1)))),
                                           "child_axis_vs_nominal_deg": float(np.degrees(np.arccos(np.clip(h["j_child"] @ jc0, -1, 1)))),
                                           "rms_rad_s": h["rms_rad_s"], "rel_rms": h["rel_rms"], "n_samples": h["n_samples"],
                                           "n_alt_solutions": h["n_alt_solutions"]})
                        # the body's own hinge: femur & tibia -> knee, calcn -> ankle; tibia also keeps its ankle axis
                        if pk == "femur":
                            hinge_est[sp].append(("knee", h["j_parent"]))
                        if ck == "tibia":
                            hinge_est[sc].append(("knee", h["j_child"]))
                        if pk == "tibia":
                            hinge_est[sp].append(("ankle_in_tibia", h["j_parent"]))
                        if ck == "calcn":
                            hinge_est[sc].append(("ankle", h["j_child"]))
        rows += hinge_rows
        for sid, d in data.items():
            body = BY_SID[sid].body
            Cn = c_nom(sid)
            rec = {"body": body, "C_nom": Cn.tolist()}
            if body == "pelvis":
                for m in METHODS:
                    rec[m] = {"C": Cn.tolist(), "note": "pelvis held at C_nom"}
                S[sid] = rec
                continue
            mB = model_axis_for(body, axes)
            mS = Cn.T @ mB
            # FA_PCA
            jp, frac = pca_axis(d["gyro_dps"], mS)
            rec["FA_PCA"] = {"axis_sensor": jp.tolist(), "axis_nom_body": (Cn @ jp).tolist(), "explained_frac": frac}
            # FA_HINGE
            own = "knee" if body.startswith(("femur", "tibia")) else "ankle"
            js = [j for k, j in hinge_est[sid] if k == own]
            if js:
                jm = _unit(np.sum([j * np.sign(j @ js[0]) for j in js], axis=0))
                rec["FA_HINGE"] = {"axis_sensor": jm.tolist(), "axis_nom_body": (Cn @ jm).tolist(), "n_pairs": len(js)}
            ja = [j for k, j in hinge_est[sid] if k == "ankle_in_tibia"]
            if ja:
                rec["ankle_axis_in_tibia_sensor"] = _unit(np.sum([j * np.sign(j @ ja[0]) for j in ja], axis=0)).tolist()
            # RSS axes (selected restart, original fit)
            rj = ORIG_PROCESSED / "rss" / f"{sess}__{sid}__ssa.json"
            if rj.exists():
                r = read_json(rj)
                A = np.asarray(r["A"])
                cosk = np.abs(A @ mB)
                k_near = int(np.argmax(cosk))
                k_amp = r["assignment_primary"].get("dominant_source")
                rec["RSS_FA"] = {"source": k_near, "axis_nom_body": A[k_near].tolist(),
                                 "angle_to_model_axis_deg": float(np.degrees(np.arccos(min(1.0, cosk[k_near]))))}
                if k_amp is not None:
                    rec["RSS_FA_AMP"] = {"source": int(k_amp), "axis_nom_body": A[int(k_amp)].tolist(),
                                         "angle_to_model_axis_deg": float(np.degrees(np.arccos(min(1.0, cosk[int(k_amp)]))))}
                rec["C_hat_primary"] = r["C_hat_primary"]
                rec["C_hat_sensitivity"] = r["C_hat_sensitivity"]
            # corrected mountings
            for m in ("FA_PCA", "FA_HINGE", "RSS_FA", "RSS_FA_AMP"):
                if m in rec:
                    C = min_corr(Cn, np.asarray(rec[m]["axis_nom_body"]), mB)
                    rec[m]["C"] = C.tolist()
                    rec[m]["axis_vs_model_axis_deg"] = float(np.degrees(np.arccos(np.clip(abs(_unit(rec[m]["axis_nom_body"]) @ mB), -1, 1))))
                    rec[m]["angle_from_nominal_deg"] = float(rot.geodesic_deg(C, Cn))
            if "FA_HINGE" in rec:
                if body.startswith("calcn"):
                    from rgv.orient import stance_up

                    up, nq = stance_up(d["acc"], d["gyro_dps"])
                    if up is not None:
                        # the hinge axis sign is ambiguous when it lies ~90 deg from the nominal guess: of the two
                        # TRIAD solutions (+j / -j; they differ by 180 deg about vertical) take the one closer to C_nom
                        js = np.asarray(rec["FA_HINGE"]["axis_sensor"])
                        Cs = [triad(np.array([0.0, 1.0, 0.0]), mB, up, sg * js) for sg in (1.0, -1.0)]
                        C = min(Cs, key=lambda X: float(rot.geodesic_deg(X, Cn)))
                        Cg = rot.minimal_rotation(Cn @ up, np.array([0.0, 1.0, 0.0])) @ Cn
                        rec["FOOT_G"] = {"C": Cg.tolist(), "angle_from_nominal_deg": float(rot.geodesic_deg(Cg, Cn)),
                                         "note": "stance gravity only: minimal rotation taking C_nom up_S to body +Y"}
                        rec["FA_HINGE_G"] = {"C": C.tolist(), "stance_up_sensor": up.tolist(), "n_quiet": nq,
                                             "angle_from_nominal_deg": float(rot.geodesic_deg(C, Cn)),
                                             "residual_ankle_axis_deg": float(np.degrees(np.arccos(np.clip(
                                                 (C @ np.asarray(rec["FA_HINGE"]["axis_sensor"])) @ mB, -1, 1)))),
                                             "nominal_up_error_deg": float(np.degrees(np.arccos(np.clip((Cn @ up)[1], -1, 1))))}
                else:
                    rec["FA_HINGE_G"] = dict(rec["FA_HINGE"])
            S[sid] = rec
        out["sessions"][sess] = S
    pd.DataFrame(rows).to_csv(DIAG / "hinge_axes.csv", index=False)
    write_json(PROCESSED / "functional_matrices.json", out)
    return summarise(out)


def summarise(out: dict) -> dict:
    rows = []
    for sess, S in out["sessions"].items():
        for sid, rec in S.items():
            if rec["body"] == "pelvis":
                continue
            r = {"session_id": sess, "sid": sid, "body": rec["body"]}
            for m in METHODS:
                if m in rec and "C" in rec[m]:
                    r[f"{m}_angle_from_nominal_deg"] = rec[m].get("angle_from_nominal_deg")
                    r[f"{m}_axis_vs_model_deg"] = rec[m].get("axis_vs_model_axis_deg")
            if "C_hat_primary" in rec:
                Cn = np.asarray(rec["C_nom"])
                r["AMP_angle_from_nominal_deg"] = float(rot.geodesic_deg(np.asarray(rec["C_hat_primary"]), Cn))
            if "FA_HINGE" in rec and "RSS_FA" in rec:
                a, b = _unit(rec["FA_HINGE"]["axis_nom_body"]), _unit(rec["RSS_FA"]["axis_nom_body"])
                r["RSS_FA_vs_HINGE_axis_deg"] = float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))
            if "FA_HINGE" in rec and "FA_PCA" in rec:
                a, b = _unit(rec["FA_HINGE"]["axis_nom_body"]), _unit(rec["FA_PCA"]["axis_nom_body"])
                r["PCA_vs_HINGE_axis_deg"] = float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))
            if "FA_HINGE" in rec and "RSS_FA_AMP" in rec:
                a, b = _unit(rec["FA_HINGE"]["axis_nom_body"]), _unit(rec["RSS_FA_AMP"]["axis_nom_body"])
                r["RSS_FA_AMP_vs_HINGE_axis_deg"] = float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))
            if "FOOT_G" in rec:
                r["FOOT_G_angle_from_nominal_deg"] = rec["FOOT_G"]["angle_from_nominal_deg"]
            if "RSS_FA_AMP" in rec:
                r["RSS_FA_AMP_source_is_nearest"] = rec["RSS_FA_AMP"]["source"] == rec["RSS_FA"]["source"]
            if rec["body"].startswith("calcn") and "FA_HINGE_G" in rec:
                r["calcn_nominal_up_error_deg"] = rec["FA_HINGE_G"].get("nominal_up_error_deg")
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(DIAG / "functional_axes_summary.csv", index=False)
    g = df.assign(kind=df.body.str.replace("_[lr]$", "", regex=True)).groupby("kind").median(numeric_only=True).round(2)
    s = {"by_body_median": g.to_dict("index")}
    write_json(DIAG / "functional_axes_summary.json", s)
    return s
