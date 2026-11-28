"""Frame-allocation check against the OpenSense reference (public OpenSense gait dataset, Xsens, walking).

Where the in-house data have no truth, the OpenSense dataset has
  * OpenSense's own IMU frames (model_Rajagopal2015_calibrated.osim: IMUPlacer with the model posed from the
    optical IK at t0) for pelvis, femurs, tibias -- the reference sensor-to-segment allocation C_ref;
  * optical-motion-capture IK (Mocap/ikResults/walking_IK.mot) -- the reference joint angles;
  * raw exports of the two foot IMUs (not used by OpenSense): their C_ref is built the same way as IMUPlacer
    (optical pose at t0, same heading), checked against the calibrated model on the other sensors.
Every frame-allocation rule used on the in-house data is applied here with the SAME code (attitude table with
zero heading, RSS fit + amplitude rule, Klein-consistent RSS, hinge + flat-foot gravity, OpenSense IK, direct
decomposition) and scored on hip and ankle (and knee) against the optical reference.

Windows (released, synchronised clock): calibration [0, 60) s -> RSS / functional fits; evaluation [60, 180) s.
Orientation input: the Xsens on-board fused orientation (magnetometer-aided), so drift is not a factor.
"""

from __future__ import annotations

import json
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import jointkin
from .paths import REPO, ROOT, activate, orig_config, write_json

activate()
from rgv import rot  # noqa: E402

DATA = REPO / "Sample_Data" / "Public_Datasets" / "OpenSense Gait Dataset"
OUT = ROOT / "opensense_check"
VENDOR = REPO / "RSS_GS" / "_deps" / "RSS_Corrected_Validation" / "opensense_src"
SUBJECTS = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]          # Subject06 has no optical IK
SENSORS = {"pelvis_imu": "pelvis", "femur_r_imu": "femur_r", "femur_l_imu": "femur_l", "tibia_r_imu": "tibia_r",
           "tibia_l_imu": "tibia_l", "calcn_r_imu": "calcn_r", "calcn_l_imu": "calcn_l"}
FS = 100.0
CAL = (0.0, 60.0)
EVAL = (60.0, 180.0)
Q_X2O = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])   # Rx(-90 deg): Xsens Z-up global -> OpenSim Y-up ground
KLEIN = [np.diag(d) for d in ([1.0, 1, 1], [1.0, -1, -1], [-1.0, 1, -1], [-1.0, -1, 1])]
CONDITIONS = {
    "REF_TH": "OpenSense reference frames, true (magnetometer) headings  [= OpenSense IMU IK]",
    "REF": "OpenSense reference frames, zero initial heading (our convention)",
    "NOM": "axis-aligned nominal frames (C_ref snapped to the nearest signed permutation; drawing analogue)",
    "RSS_AMP": "regular RSS: fit + amplitude assignment (original P3 rule)",
    "RSS_K": "corrected RSS: Klein-consistent assignment",
    "FHG": "nominal, calcn = ankle hinge axis + flat-foot gravity (revised primary R1)",
}
COORDS = [f"{c}_{s}" for s in ("r", "l") for c in ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle")]


# ------------------------------------------------------------------------------------------------ loading
def _subject_dir(s: int) -> Path:
    return DATA / f"Subject{s:02d}"


def mapping(s: int) -> dict:
    """name_in_model -> sensor id, INCLUDING the commented-out foot sensors."""

    text = (_subject_dir(s) / "walking" / "IMU" / "myIMUMappings_walking.xml").read_text(errors="replace")
    prefix = re.search(r"<trial_prefix>\s*(.*?)\s*</trial_prefix>", text, flags=re.S).group(1)
    out = {}
    for m in re.finditer(r'<ExperimentalSensor\s+name="_?([^"]+)"\s*>(.*?)</ExperimentalSensor>', text, flags=re.S):
        nm = re.search(r"<name_in_model>\s*(\w+)\s*</name_in_model>", m.group(2))
        if nm:
            out[nm.group(1)] = m.group(1)
    return {"prefix": prefix, "sensors": out}


def read_txt(path: Path) -> dict:
    skip = 0
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith("//"):
                skip += 1
            else:
                break
    cols = [f"Mat[{i}][{j}]" for i in (1, 2, 3) for j in (1, 2, 3)] + ["Acc_X", "Acc_Y", "Acc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z"]
    df = pd.read_csv(path, sep="\t", skiprows=skip, usecols=lambda c: c in cols, dtype=float)
    R = np.stack([df[[f"Mat[{i}][{j}]" for j in (1, 2, 3)]].to_numpy() for i in (1, 2, 3)], axis=1)  # R_global<-sensor
    return {"R": R, "acc": df[["Acc_X", "Acc_Y", "Acc_Z"]].to_numpy(), "gyr": df[["Gyr_X", "Gyr_Y", "Gyr_Z"]].to_numpy()}


def _read_sto_R(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    from rgvr.attitude import read_orientation_sto

    tab = read_orientation_sto(path)
    with open(path) as fh:
        lines = fh.readlines()
    i = next(k for k, l in enumerate(lines) if l.strip().lower() == "endheader")
    t = np.array([float(l.split("\t")[0]) for l in lines[i + 2:] if l.strip()])
    return t, {k: rot.q_to_R(v / np.linalg.norm(v, axis=1, keepdims=True)) for k, v in tab.items()}


def _speed(R):
    d = np.einsum("tji,tjk->tik", R[:-1], R[1:])
    return np.degrees(np.arccos(np.clip((np.trace(d, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def load(s: int) -> dict:
    """Aligned per-sensor data on the released clock: R_file (Xsens global <- sensor, released heading), acc, gyro."""

    sdir = _subject_dir(s) / "walking"
    t, Rsto = _read_sto_R(sdir / "IMU" / "xsens" / "walking_orientations.sto")
    mp = mapping(s)
    raw = {}
    for name in SENSORS:
        sid = mp["sensors"].get(name)
        f = sdir / "IMU" / "xsens" / "LowerExtremity" / f"{mp['prefix']}_{sid}.txt" if sid else None
        if f is not None and f.exists():
            raw[name] = read_txt(f)
    # offset k from the pelvis rotation-speed profile (invariant to the constant heading), then R_c exactly
    from scipy.signal import fftconvolve

    a, b = _speed(Rsto["pelvis_imu"]), _speed(raw["pelvis_imu"]["R"])
    a, b = a - a.mean(), b - b.mean()
    xc = fftconvolve(b, a[::-1], mode="valid")
    k = int(np.argmax(xc))
    n = len(t)
    Rc_s = np.einsum("tij,tkj->tik", Rsto["pelvis_imu"], raw["pelvis_imu"]["R"][k:k + n])
    Rc = rot.q_to_R(rot.R_to_q(Rc_s[n // 2]))
    out = {"time": t - t[0], "k": k, "align_dev_deg": {}}
    for name, d in raw.items():
        if len(d["R"]) < k + n:
            continue
        R = np.einsum("ij,tjk->tik", Rc, d["R"][k:k + n])
        if name in Rsto:
            out["align_dev_deg"][name] = float(np.max(rot.geodesic_deg(np.einsum("tji,tjk->tik", R, Rsto[name]))))
        out[name] = {"R_file": R, "acc": d["acc"][k:k + n], "gyr_dps": np.degrees(d["gyr"][k:k + n])}
    return out


def optical(s: int) -> dict:
    from rgv import opensense as os_

    tab = os_.read_mot(_subject_dir(s) / "walking" / "Mocap" / "ikResults" / "walking_IK.mot")
    return {"time": tab["time"] - tab["time"][0], "cols": {k: os_.coordinate_deg(tab, k) for k in tab["columns"]}}


def calibrated_offsets(s: int) -> dict[str, np.ndarray]:
    """C_ref = R_BS of every IMU frame in OpenSense's calibrated model (IMUPlacer output)."""

    from rgv.opensense import _osim

    osim = _osim()
    m = osim.Model(str(_subject_dir(s) / "walking" / "IMU" / "xsens" / "model_Rajagopal2015_calibrated.osim"))
    m.initSystem()
    out = {}
    for name in SENSORS:
        try:
            fr = osim.PhysicalOffsetFrame.safeDownCast(m.getComponent(f"/bodyset/{SENSORS[name]}/{name}"))
        except Exception:
            fr = None
        if fr is None:
            continue
        T = fr.findTransformInBaseFrame()          # keep the Transform alive: .R() refers into it
        Rm = T.R()
        out[name] = np.array([[Rm.get(i, j) for j in range(3)] for i in range(3)])
        ok, _, _ = rot.is_proper_rotation(out[name], 1e-6)
        if not ok:
            raise ValueError(f"S{s}: calibrated offset of {name} is not a rotation")
    return out


def body_R_from_coords(coords_deg: dict[str, float], model) -> dict[str, np.ndarray]:
    return {b: model.body_R(coords_deg, b) for b in set(SENSORS.values())}


class _FK(jointkin._Model):
    def __init__(self, path: Path):
        from rgv.opensense import _osim

        osim = _osim()
        self.m = osim.Model(str(path))
        self.s = self.m.initSystem()
        self.cs = self.m.getCoordinateSet()

    def bodies(self, coords_rad: dict[str, float]) -> dict[str, np.ndarray]:
        for i in range(self.cs.getSize()):
            c = self.cs.get(i)
            c.setValue(self.s, float(coords_rad.get(c.getName(), 0.0)), False)
        self.m.realizePosition(self.s)
        bs = self.m.getBodySet()
        return {b: jointkin._R(bs.get(b).getTransformInGround(self.s).R()) for b in set(SENSORS.values())}


# ------------------------------------------------------------------------------------- frame allocation
def snap(C: np.ndarray) -> tuple[np.ndarray, float]:
    perms = rot.proper_signed_permutations()
    d = [float(rot.geodesic_deg(P, C)) for P in perms]
    i = int(np.argmin(d))
    return perms[i].astype(float), d[i]


def reference_frames(s: int, D: dict, opt: dict) -> dict:
    """C_ref for every sensor + heading H (OpenSim ground <- Xsens-file global after Q_X2O)."""

    Ccal = calibrated_offsets(s)
    fk = _FK(_subject_dir(s) / "model_Rajagopal2015_scaled.osim")
    i0 = 0
    names = [c for c in opt["cols"] if not c.endswith(("_tx", "_ty", "_tz"))]
    RB0 = fk.bodies({c: np.radians(opt["cols"][c][i0]) for c in names})
    # heading from the pelvis: H = yaw part of R_GB(t0) C_cal (Q R_file(t0))^T
    Rp = Q_X2O @ D["pelvis_imu"]["R_file"][i0]
    M = RB0["pelvis"] @ Ccal["pelvis_imu"] @ Rp.T
    psi = float(np.arctan2(M[0, 2] - M[2, 0], M[0, 0] + M[2, 2]))
    H = np.array([[np.cos(psi), 0, np.sin(psi)], [0, 1, 0], [-np.sin(psi), 0, np.cos(psi)]])
    tilt_resid = float(rot.geodesic_deg(H, M))
    out, check = {}, {}
    for name, body in SENSORS.items():
        if name not in D:
            continue
        C0 = RB0[body].T @ H @ Q_X2O @ D[name]["R_file"][i0]          # IMUPlacer construction at t0
        if name in Ccal:
            check[name] = float(rot.geodesic_deg(C0, Ccal[name]))
            out[name] = Ccal[name]
        else:
            out[name] = C0
    return {"C_ref": out, "H": H, "heading_tilt_residual_deg": tilt_resid, "placer_vs_calibrated_deg": check}


def _cycles(n: int, period_s: float = 1.2) -> list[tuple[int, int]]:
    L = int(period_s * FS)
    return [(a, a + L - 1) for a in range(0, n - L, L)]


def rss_fit_job(args) -> dict:
    s, name, Cnom, q_rel = args
    activate()
    from rss.model import quaternions_to_integrated_body_angles
    from rgv import assign, rssfit

    cfg = orig_config()
    c = quaternions_to_integrated_body_angles(q_rel)
    c = c if c.shape[0] == 3 else c.T
    chans = Cnom @ c
    rows = rssfit.fit_restarts(chans, cfg["rss"], int(cfg["rss"]["n_restarts"]), int(cfg["rss"]["restart_seed"]))
    Ls = np.array([r["best_loss"] for r in rows])
    best = int(np.argmin(Ls))
    A = np.asarray(rows[best]["A"])
    amps = assign.cycle_amplitudes(rows[best]["source_angles"], _cycles(chans.shape[1]))
    body = SENSORS[name]
    a = assign.choose(A, body, amps, "amplitude", float(cfg["assignment"]["admissible_max_deg"]))
    C_amp = np.asarray(a["P"]) @ A @ Cnom
    # Klein-consistent: lowest-loss restart whose nearest Klein flip keeps the correction within 90 deg
    cand = []
    for r in rows:
        Ar = np.asarray(r["A"])
        th = [float(rot.geodesic_deg(K @ Ar)) for K in KLEIN]
        j = int(np.argmin(th))
        if th[j] <= 90.0:
            cand.append((r["best_loss"], KLEIN[j] @ Ar @ Cnom))
    C_k = min(cand, key=lambda x: x[0])[1] if cand else Cnom
    return {"subject": s, "sensor": name, "C_amp": C_amp.tolist(), "C_k": C_k.tolist(), "amp_flag": a["flag"],
            "amp_theta_deg": a["theta_deg"], "loss_best": float(Ls.min()), "n_klein_cand": len(cand),
            "P_amp_is_klein": bool(any(np.allclose(np.asarray(a["P"]), K) for K in KLEIN))}


def functional_calcn(D: dict, side: str, Cnom_t: np.ndarray, Cnom_c: np.ndarray, sl: slice) -> np.ndarray:
    """R1 foot: ankle hinge axis (Seel, tibia/calcn gyro pair) + flat-foot gravity (TRIAD, gravity primary)."""

    from rgvr.functional import hinge, model_axes, triad

    ax = model_axes()
    jt0 = Cnom_t.T @ ax[f"ankle_{side}_in_parent"]
    jc0 = Cnom_c.T @ ax[f"ankle_{side}_in_child"]
    h = hinge(D[f"tibia_{side}_imu"]["gyr_dps"][sl], D[f"calcn_{side}_imu"]["gyr_dps"][sl], jt0, jc0)
    acc, g = D[f"calcn_{side}_imu"]["acc"][sl], D[f"calcn_{side}_imu"]["gyr_dps"][sl]
    q = (np.linalg.norm(g, axis=1) < 30.0) & (np.abs(np.linalg.norm(acc, axis=1) - 9.80665) < 1.5)
    up = np.median(acc[q], axis=0)                      # Xsens: standard accelerometer sign (+up at rest)
    up /= np.linalg.norm(up)
    mB = ax[f"ankle_{side}_in_child"]
    Cs = [triad(np.array([0.0, 1.0, 0.0]), mB, up, sg * h["j_child"]) for sg in (1.0, -1.0)]
    return min(Cs, key=lambda C: float(rot.geodesic_deg(C, Cnom_c)))


# -------------------------------------------------------------------------------------------- pipeline
def prepare(workers: int = 40) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cache").mkdir(exist_ok=True)
    mats, info, jobs, payload = {}, [], [], {}
    for s in SUBJECTS:
        D = load(s)
        opt = optical(s)
        ref = reference_frames(s, D, opt)
        np.savez_compressed(OUT / "cache" / f"S{s:02d}.npz", time=D["time"],
                            **{f"{n}__{k}": D[n][k] for n in SENSORS if n in D for k in ("R_file", "acc", "gyr_dps")})
        sens = [n for n in SENSORS if n in D]
        a0, a1 = int(CAL[0] * FS), int(CAL[1] * FS)
        M = {"REF": {}, "NOM": {}, "snap_resid_deg": {}}
        for n in sens:
            Cn, d = snap(ref["C_ref"][n])
            M["REF"][n], M["NOM"][n], M["snap_resid_deg"][n] = ref["C_ref"][n], Cn, d
            R = Q_X2O @ D[n]["R_file"][a0:a1]                              # any constant left factor cancels
            q_rel = rot.qcontinuous(rot.R_to_q(np.einsum("ji,tjk->tik", R[0], R)))
            jobs.append((s, n, Cn, q_rel))
        payload[s] = {"D": None, "ref": ref, "M": M, "sens": sens}
        info.append({"subject": s, "n_samples": len(D["time"]), "sensors": sens, "raw_offset": D["k"],
                     "align_dev_deg_max": max(D["align_dev_deg"].values()), "heading_tilt_residual_deg": ref["heading_tilt_residual_deg"],
                     "placer_vs_calibrated_deg_max": max(ref["placer_vs_calibrated_deg"].values()),
                     "opt_samples": len(opt["time"])})
    fits = []
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(rss_fit_job, j) for j in jobs]
        for f in as_completed(futs):
            try:
                fits.append(f.result())
            except Exception:
                fits.append({"error": traceback.format_exc()[-400:]})
    pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("C_")} for r in fits]).to_csv(OUT / "rss_fits.csv", index=False)
    for s in SUBJECTS:
        p = payload[s]
        M = p["M"]
        M["RSS_AMP"] = {r["sensor"]: np.asarray(r["C_amp"]) for r in fits if r.get("subject") == s}
        M["RSS_K"] = {r["sensor"]: np.asarray(r["C_k"]) for r in fits if r.get("subject") == s}
        D = load(s)
        M["FHG"] = dict(M["NOM"])
        for side in ("l", "r"):
            if f"calcn_{side}_imu" in D and f"tibia_{side}_imu" in D:
                M["FHG"][f"calcn_{side}_imu"] = functional_calcn(D, side, M["NOM"][f"tibia_{side}_imu"], M["NOM"][f"calcn_{side}_imu"],
                                                                 slice(int(CAL[0] * FS), int(CAL[1] * FS)))
        mats[s] = {"H": p["ref"]["H"].tolist(),
                   "methods": {m: {n: np.asarray(C).tolist() for n, C in M[m].items()} for m in ("REF", "NOM", "RSS_AMP", "RSS_K", "FHG")},
                   "snap_resid_deg": M["snap_resid_deg"], "placer_vs_calibrated_deg": p["ref"]["placer_vs_calibrated_deg"]}
    write_json(OUT / "frames.json", mats)
    pd.DataFrame(info).to_csv(OUT / "subjects.csv", index=False)
    return {"subjects": len(info), "rss_fits": len(fits), "fit_errors": sum("error" in r for r in fits)}


# --------------------------------------------------------------------------- attitude, IK, direct, score
def _proj(C: np.ndarray) -> np.ndarray:
    """Nearest exact rotation (the calibrated .osim stores offsets at ~1e-6 precision)."""

    U, _, Vt = np.linalg.svd(C)
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt

def _tables(s: int, cond: str, frames: dict) -> tuple[dict, dict, np.ndarray]:
    from rgvr.attitude import table

    z = np.load(OUT / "cache" / f"S{s:02d}.npz")
    t = z["time"]
    e0, e1 = int(EVAL[0] * FS), min(int(EVAL[1] * FS), len(t))
    H = np.asarray(frames[str(s)]["H"])
    meth = "REF" if cond in ("REF_TH", "REF") else cond
    tabs, offs = {}, {}
    for n, body in SENSORS.items():
        key = f"{n}__R_file"
        if key not in z.files or n not in frames[str(s)]["methods"][meth]:
            continue
        C = _proj(np.asarray(frames[str(s)]["methods"][meth][n]))
        R = Q_X2O @ z[key][e0:e1]
        if cond == "REF_TH":
            tabs[n] = rot.qcontinuous(rot.R_to_q(np.einsum("ij,tjk->tik", H, R)))
        else:                                                    # zero initial heading at the window start
            q_rel = rot.qcontinuous(rot.R_to_q(np.einsum("ji,tjk->tik", R[0], R)))
            up = R[0].T @ np.array([0.0, 1.0, 0.0])                 # gravity 'up' in the sensor frame at t0
            tabs[n] = table(q_rel, up, C)
        offs[n] = (body, C)
    return tabs, offs, t[e0:e1] - t[e0]


def _ik_job(args):
    s, cond, frames = args
    activate()
    from rgv.opensense import build_model, run_ik, write_orientation_sto

    tabs, offs, tt = _tables(s, cond, frames)
    od = OUT / "ik" / f"S{s:02d}" / cond
    od.mkdir(parents=True, exist_ok=True)
    mdl = od / "model.osim"
    build_model(offs, mdl)
    sto = od / "orientations.sto"
    write_orientation_sto(sto, tt, tabs, FS)
    t0 = time.perf_counter()
    run_ik(mdl, sto, od, {n: 1.0 for n in tabs}, (0.0, float(tt[-1])), 1e-5)
    # direct decomposition with the same frames
    RB = {offs[n][0]: np.einsum("tij,kj->tik", rot.q_to_R(q), offs[n][1]) for n, q in tabs.items()}
    cols = {}
    for side in ("r", "l"):
        for j, (prox, dist, coords) in jointkin.JOINTS.items():
            P, Dd = prox.format(s=side), dist.format(s=side)
            if P in RB and Dd in RB:
                Mrel = np.einsum("tji,tjk->tik", RB[P], RB[Dd])
                if j == "hip":
                    ang = jointkin.hip_angles(Mrel, side)
                    for k, c in enumerate(coords):
                        cols[c.format(s=side)] = ang[:, k]
                else:
                    cols[coords[0].format(s=side)] = jointkin.path_angle(Mrel, j, side)[0]
    pd.DataFrame({"time": tt, **cols}).to_csv(od / "direct.csv", index=False)
    return {"subject": s, "condition": cond, "ik_s": time.perf_counter() - t0}


def run_ik_all(workers: int = 40) -> dict:
    frames = json.loads((OUT / "frames.json").read_text())
    jobs = [(s, c, frames) for s in SUBJECTS for c in CONDITIONS
            if not any(p for p in (OUT / "ik" / f"S{s:02d}" / c).glob("*.mot") if "rror" not in p.name)]
    done, failed = [], []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_ik_job, j): j[:2] for j in jobs}
        for f in as_completed(futs):
            try:
                done.append(f.result())
            except Exception:
                failed.append((futs[f], traceback.format_exc()[-400:]))
    return {"done": len(done), "failed": failed}


def _metrics(y, g):
    ok = np.isfinite(y) & np.isfinite(g)
    y, g = y[ok], g[ok]
    yc, gc = y - y.mean(), g - g.mean()
    return {"rmse": float(np.sqrt(np.mean((y - g) ** 2))), "bias": float(np.mean(y - g)),
            "rmse_centered": float(np.sqrt(np.mean((yc - gc) ** 2))),
            "r": float(np.sum(yc * gc) / np.sqrt(np.sum(yc ** 2) * np.sum(gc ** 2))), "n": int(ok.sum())}


def score() -> dict:
    from rgv import opensense as os_

    rows = []
    for s in SUBJECTS:
        opt = optical(s)
        e0 = int(EVAL[0] * FS)
        # published OpenSense IMU IK (uniform weights) as a comparator
        pub = sorted((_subject_dir(s) / "walking" / "IMU" / "xsens" / "IKResults" / "IKWithErrorsUniformWeights").glob("*.mot"))
        pub = [p for p in pub if "rror" not in p.name]
        srcs = {}
        if pub:
            tp = os_.read_mot(pub[0])
            srcs[("OPENSENSE_PUBLISHED", "ik")] = (tp["time"] - tp["time"][0], {c: os_.coordinate_deg(tp, c) for c in tp["columns"]}, 0.0)
        for cond in CONDITIONS:
            od = OUT / "ik" / f"S{s:02d}" / cond
            mots = [p for p in od.glob("*.mot") if "rror" not in p.name]
            if mots:
                tm = os_.read_mot(mots[0])
                srcs[(cond, "ik")] = (tm["time"], {c: os_.coordinate_deg(tm, c) for c in tm["columns"]}, EVAL[0])
            if (od / "direct.csv").exists():
                dd = pd.read_csv(od / "direct.csv")
                srcs[(cond, "direct")] = (dd.time.to_numpy(), {c: dd[c].to_numpy() for c in dd.columns if c != "time"}, EVAL[0])
        for (cond, solver), (tt, cols, off) in srcs.items():
            for c in COORDS:
                if c not in cols or c not in opt["cols"]:
                    continue
                tg = tt + off
                sel = (tg >= EVAL[0]) & (tg < EVAL[1])
                g = np.interp(tg[sel], opt["time"], opt["cols"][c])
                rows.append({"subject": s, "condition": cond, "solver": solver, "coordinate": c, **_metrics(cols[c][sel], g)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "angle_metrics.csv", index=False)
    df["joint"] = df.coordinate.str.replace("_[lr]$", "", regex=True)
    summ = df.groupby(["solver", "condition", "joint"]).agg(rmse=("rmse", "median"), r=("r", "median"), abs_bias=("bias", lambda x: np.median(np.abs(x))),
                                                            crmse=("rmse_centered", "median")).reset_index()
    summ.to_csv(OUT / "angle_summary.csv", index=False)
    return {"rows": len(df)}


def frame_errors() -> dict:
    """Per segment and method: total frame error vs C_ref and the error of each anatomical axis
    (body X anterior, Y long axis, Z flexion axis) expressed in sensor coordinates."""

    frames = json.loads((OUT / "frames.json").read_text())
    rows = []
    for s, F in frames.items():
        Cr = F["methods"]["REF"]
        for m in ("NOM", "RSS_AMP", "RSS_K", "FHG"):
            for n, C in F["methods"][m].items():
                C, R = np.asarray(C), np.asarray(Cr[n])
                rec = {"subject": int(s), "method": m, "sensor": n, "segment": SENSORS[n].rsplit("_", 1)[0] if "_" in SENSORS[n] else SENSORS[n],
                       "total_deg": float(rot.geodesic_deg(C, R))}
                for k, ax in enumerate("XYZ"):
                    rec[f"axis_{ax}_deg"] = float(np.degrees(np.arccos(np.clip(C[k] @ R[k], -1, 1))))
                rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "frame_errors.csv", index=False)
    s = df.groupby(["method", "segment"])[["total_deg", "axis_X_deg", "axis_Y_deg", "axis_Z_deg"]].median().round(1)
    s.to_csv(OUT / "frame_errors_summary.csv")
    return {"rows": len(df)}
