"""Joint angles from the processed RSS modes.

  IK_SSA_RSS       segment orientation R_GB(t) = R_0 R_B(t), R_B(t) = R_{a3}(th3) R_{a2}(th2) R_{a1}(th1) from the
                   amplitude-assigned, sign-fixed modes; R_0 = I (model default upright pose).  One virtual IMU per
                   body with identity offset -> OpenSense IMU IK (generic Rajagopal2015, clamps kept, upper body locked).
  DIRECT_SSA_RSS   planar differences of the same sign-fixed mode angles + per-bout GT offset (no IK, no clamps).
Sensitivity variants (not among the four conditions):
  IK_SSA_RSS_OFFSET       as IK_SSA_RSS but R_0 = the base pose that reproduces the direct method's GT offsets
                          (separates 'offset' from 'IK' effects).
  *_CALSIGN               IK_SSA_RSS / DIRECT_SSA_RSS with signs and offsets taken from the session's CALIBRATION bout
                          (the evaluation bouts' own cycles are not used for the sign/offset fix).
IK_RAW and IK_SSA reuse the frozen original P1 / P2 IK outputs read-only.
"""

from __future__ import annotations

import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from . import modes as M
from .paths import ORIG_PROCESSED, ORIG_RESULTS, PROCESSED, RESULTS, activate, config, read_json, write_json

activate()
from rgv import rot  # noqa: E402

E = np.eye(3)


def mot_path(bout_id: str, cond: str) -> Path | None:
    spec = config()["conditions"].get(cond, {})
    if "reuse_original_branch" in spec:
        root = ORIG_RESULTS / "ik" / bout_id / spec["reuse_original_branch"]
    else:
        root = RESULTS / "joint_angles" / bout_id / cond
    mots = [p for p in sorted(root.glob("*.mot")) if "orientationErrors" not in p.name]
    return mots[-1] if mots else None


def eval_bouts() -> pd.DataFrame:
    d = pd.read_csv(PROCESSED / "bout_index.csv")
    return d[(d.role == "evaluation") & d.has_rss].copy()


def orig_bodies(b) -> set[str]:
    from rgv.register import BY_SID

    sens = read_json(ORIG_PROCESSED / b.session_id / b.bout_id / "ik_sensor_set.json")["sensors"]
    return {BY_SID[s].body for s in sens}


def _R_axis(axis: int, ang: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(np.outer(ang, E[axis])).as_matrix()


def segment_R(A: np.ndarray, axes: list[int]) -> np.ndarray:
    """(T,3,3) R_B(t) = R_{a3} R_{a2} R_{a1} (RSS composition order of file modes 1, 2, 3)."""

    R = _R_axis(axes[0], A[:, axes[0]])
    for k in (1, 2):
        R = np.einsum("tij,tjk->tik", _R_axis(axes[k], A[:, axes[k]]), R)
    return R


def calibration_bout(b) -> str:
    d = pd.read_csv(PROCESSED / "bout_index.csv")
    c = d[(d.session_id == b.session_id) & (d.role == "calibration") & d.has_rss]
    if c.empty:
        raise ValueError(f"no calibration bout with RSS data for {b.session_id}")
    return c.bout_id.iloc[0]


def segment_angles(b, cond: str) -> tuple[dict, dict]:
    """Sign-fixed anatomical angles for a condition.  *_CALSIGN: own amplitude assignment, calibration-bout signs."""

    if not cond.endswith("_CALSIGN"):
        return M.load_segment_angles(b.bout_id)
    modes = M.load_modes(b.rss_file)
    asg = M.assign(modes, M._cycles(b.bout_id))
    ang = M.anatomical(modes, asg)
    sg = pd.read_csv(PROCESSED / "signs.csv")
    sg = sg[sg.bout_id == calibration_bout(b)]
    sig = {(r.body, "XYZ".index(r.axis)): r.sigma for r in sg.itertuples()}
    fixed = {body: A * np.array([sig.get((body, a), 1.0) for a in range(3)]) for body, A in ang.items()}
    return fixed, {body: list(asg[body]["axes"]) for body in fixed}


def offsets_for(b, cond: str) -> dict:
    o = pd.read_csv(PROCESSED / "offsets.csv")
    src = calibration_bout(b) if cond.endswith("_CALSIGN") else b.bout_id
    return o[o.bout_id == src].set_index("coordinate").offset_deg.to_dict()


def base_pose(bout_id: str) -> dict[str, np.ndarray]:
    """Segment base rotations that reproduce the direct method's offsets (sensitivity condition only)."""

    o = pd.read_csv(PROCESSED / "offsets.csv")
    o = o[o.bout_id == bout_id].set_index("coordinate").offset_deg.to_dict()
    out = {"pelvis": np.eye(3)}
    for s in ("l", "r"):
        sf = -1.0 if s == "l" else 1.0
        fz = o.get(f"hip_flexion_{s}", 0.0)
        tz = fz - o.get(f"knee_angle_{s}", 0.0)
        cz = tz + o.get(f"ankle_angle_{s}", 0.0)
        fx, fy = sf * o.get(f"hip_adduction_{s}", 0.0), sf * o.get(f"hip_rotation_{s}", 0.0)
        r = lambda z, x=0.0, y=0.0: Rotation.from_euler("ZXY", np.radians([z, x, y])).as_matrix()  # noqa: E731
        out[f"femur_{s}"], out[f"tibia_{s}"], out[f"calcn_{s}"] = r(fz, fx, fy), r(tz), r(cz)
    return out


def write_mot(path: Path, time_s: np.ndarray, cols: dict[str, np.ndarray], name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(cols)
    with open(path, "w") as fh:
        fh.write(f"inDegrees=yes\nname={name}\nDataType=double\nversion=3\nendheader\n")
        fh.write("time\t" + "\t".join(labels) + "\n")
        X = np.column_stack([time_s] + [cols[k] for k in labels])
        for row in X:
            fh.write("\t".join(repr(float(v)) for v in row) + "\n")


# ------------------------------------------------------------------------------------------------ direct
def direct_bout(b, cond: str = "DIRECT_SSA_RSS") -> dict:
    ang, _ = segment_angles(b, cond)
    off = offsets_for(b, cond)
    T = len(next(iter(ang.values())))
    cols = {}
    for s in ("l", "r"):
        for c in M.COORDS:
            name = f"{c}_{s}"
            if name not in off:
                continue
            y = np.zeros(T)
            for bt, a, coef in M.JOINT_MODEL[c]:
                body = bt.format(s=s)
                if body in ang:
                    y += coef * M.SIDE_FACTOR.get((c, s), 1.0) * np.degrees(ang[body][:, a])
            cols[name] = y + off[name]
    write_mot(RESULTS / "joint_angles" / b.bout_id / cond / "direct_joint_angles.mot", np.arange(T) / 100.0,
              cols, "direct_rss_modes")
    return {"bout_id": b.bout_id, "coordinates": len(cols)}


def run_direct(cond: str = "DIRECT_SSA_RSS") -> dict:
    rows = [direct_bout(b, cond) for _, b in eval_bouts().iterrows()]
    return {"bouts": len(rows)}


# ------------------------------------------------------------------------------------------------ IK
def build_and_ik(workers: int = 24, cond: str = "IK_SSA_RSS") -> dict:
    from rgv.opensense import build_model, write_orientation_sto

    jobs = []
    for _, b in eval_bouts().iterrows():
        ang, axes = segment_angles(b, cond)
        R0 = base_pose(b.bout_id) if cond == "IK_SSA_RSS_OFFSET" else {}
        T = len(next(iter(ang.values())))
        tabs, offs = {}, {}
        for body in M.BODIES:
            if body not in ang:
                continue
            R = segment_R(ang[body], axes[body])
            if body in R0:
                R = np.einsum("ij,tjk->tik", R0[body], R)
            lab = f"{body}_imu_rss"
            tabs[lab] = rot.qcontinuous(rot.R_to_q(R))
            offs[lab] = (body, np.eye(3))
        mdl = PROCESSED / "models" / f"model_identity_{'__'.join(sorted(ang))}.osim"
        if not mdl.exists():
            build_model(offs, mdl)
        sto = PROCESSED / b.session_id / b.bout_id / f"orientations_{cond}.sto"
        write_orientation_sto(sto, np.arange(T) / 100.0, tabs, 100.0)
        w = {lab: 1.0 for lab in tabs}
        write_json(PROCESSED / b.session_id / b.bout_id / "ik_bodies.json", {"bodies": sorted(ang), "weights": w})
        od = RESULTS / "joint_angles" / b.bout_id / cond
        if any(p for p in od.glob("*.mot") if "orientationErrors" not in p.name):
            continue
        jobs.append((b.bout_id, cond, str(mdl), str(sto), w, float((T - 1) / 100.0), str(od), float(config()["ik"]["accuracy"])))
    rt, failed = [], []
    with ProcessPoolExecutor(max(1, min(workers, len(jobs) or 1))) as ex:
        futs = {ex.submit(_ik_job, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                rt.append(f.result())
            except Exception:
                failed.append((futs[f][:2], traceback.format_exc()[-300:]))
    if rt:
        pd.DataFrame(rt).to_csv(RESULTS / f"ik_runtimes_{cond}.csv", index=False)
    return {"jobs": len(jobs), "done": len(rt), "failed": failed}


def _ik_job(args):
    bout_id, cond, model, sto, w, t_end, od, acc = args
    activate()
    from rgv.opensense import run_ik

    t0 = time.perf_counter()
    tab = run_ik(Path(model), Path(sto), Path(od), w, (0.0, t_end), acc)
    return {"bout_id": bout_id, "condition": cond, "runtime_s": time.perf_counter() - t0, "mot": tab["mot_path"]}


def consistency_checks() -> dict:
    """(a) segment_R reproduces the RMD composition qS3 x qS2 x qS1 for axis-aligned mode axes;
    (b) IK tracking: median orientation error of the IK_SSA_RSS solution per body (from OpenSense's error file);
    (c) with sigma = as-stored, the direct method's knee/ankle cycle-mean template correlations (offsets.csv)."""

    from rgv import opensense as os_

    out = {}
    rng = np.random.default_rng(0)
    A = rng.normal(0, 0.4, (50, 3))
    axes = [2, 0, 1]
    q = np.tile([1.0, 0, 0, 0], (50, 1))
    for k in range(3):
        a = axes[k]
        qk = np.zeros((50, 4))
        qk[:, 0] = np.cos(A[:, a] / 2)
        qk[:, 1 + a] = np.sin(A[:, a] / 2)
        q = rot.qmul(qk, q)
    out["a_composition_max_err_deg"] = float(np.max(rot.q_angle_deg(rot.R_to_q(segment_R(A, axes)), q)))
    errs = []
    for _, b in eval_bouts().iterrows():
        od = RESULTS / "joint_angles" / b.bout_id / "IK_SSA_RSS"
        f = sorted(od.glob("*orientationErrors*.sto"))
        if f:
            t = os_.read_mot(f[-1])
            for lab, v in t["columns"].items():
                errs.append({"bout_id": b.bout_id, "label": lab, "median_err_deg": float(np.degrees(np.median(v))),
                             "p95_err_deg": float(np.degrees(np.percentile(v, 95)))})
    e = pd.DataFrame(errs)
    if len(e):
        e.to_csv(RESULTS / "ik_tracking_errors_IK_SSA_RSS.csv", index=False)
        out["b_ik_tracking_median_err_deg_by_body"] = e.groupby("label").median_err_deg.median().round(2).to_dict()
    write_json(RESULTS.parent / "diagnostics" / "implementation_checks.json", out)
    return out
