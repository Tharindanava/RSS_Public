"""Builds the two new conditions; IK_RAW and IK_SSA reuse the frozen original P1 / P2 IK outputs read-only.

  IK_SSA_RSS      OpenSense IMU IK.  Sensor attitude table R_GS(t) = T(C,u) C dR_ssa(t) (heading H0, C_ref = C),
                  model IMU offset = C, with C = RSS_K for every sensor (rgvr.attitude.table, rgv.opensense).
  DIRECT_SSA_RSS  identical tables and mountings; body orientation R_GB = R_GS C^T, equal-weight mean per body,
                  joint coordinates from the relative rotation of proximal and distal frames (jointkin.py).
"""

from __future__ import annotations

import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import jointkin
from .paths import ORIG_MANIFESTS, ORIG_RESULTS, PROCESSED, RESULTS, activate, config, read_json, write_json

activate()
from rgv import rot  # noqa: E402
from rgv.register import BY_SID, body_weights, c_nom, ik_label  # noqa: E402
from rgvr import cache  # noqa: E402  (read-only SSA cache of the revision, built with the frozen original processing)
from rgvr.attitude import table  # noqa: E402
from rgvr.diagnostics import mountings  # noqa: E402


def mot_path(bout_id: str, cond: str) -> Path | None:
    spec = config()["conditions"][cond]
    if "reuse_original_branch" in spec:
        root = ORIG_RESULTS / "ik" / bout_id / spec["reuse_original_branch"]
    else:
        root = RESULTS / "joint_angles" / bout_id / cond
    mots = [p for p in sorted(root.glob("*.mot")) if "orientationErrors" not in p.name]
    return mots[-1] if mots else None


def eval_bouts() -> pd.DataFrame:
    s = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    return s[s.role == "evaluation"].copy()


def _mounting(src: str, sid: str, M: dict, fallbacks: list) -> np.ndarray:
    if src == "NOM":
        return c_nom(sid)
    if src in M and sid in M[src]:
        return M[src][sid]
    fallbacks.append({"sid": sid, "requested": src, "used": "NOM"})
    return c_nom(sid)


def bout_tables(b, cond: str, fallbacks: list, mounting: str | None = None) -> tuple[dict, dict, int]:
    """label -> (T,4) R_GS quaternions;  label -> (body, C).  `mounting` overrides the condition's mounting
    (used only by the template-free off-path reference diagnostic)."""

    spec = dict(config()["conditions"][cond])
    if mounting:
        spec["mounting"] = mounting
    M = mountings(b.session_id)
    tabs, offs, T = {}, {}, 0
    for sid in cache.bout_sensors(b):
        C = _mounting(spec["mounting"], sid, M, fallbacks)
        ok, _, det = rot.is_proper_rotation(C, 1e-6)
        if not ok:
            raise ValueError(f"{cond} {sid}: improper mounting (det {det})")
        d = cache.load(b.bout_id, sid)
        Cref = C if spec["heading"] == "H0" else c_nom(sid)
        tabs[ik_label(sid)] = table(d["q_ssa"], d["up_ssa"], Cref)
        offs[ik_label(sid)] = (BY_SID[sid].body, C)
        T = len(d["q_ssa"])
    return tabs, offs, T


def write_mot(path: Path, time_s: np.ndarray, cols: dict[str, np.ndarray], name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(cols)
    with open(path, "w") as fh:
        fh.write(f"inDegrees=yes\nname={name}\nDataType=double\nversion=3\nendheader\n")
        fh.write("time\t" + "\t".join(labels) + "\n")
        X = np.column_stack([time_s] + [cols[k] for k in labels])
        for row in X:
            fh.write("\t".join(repr(float(v)) for v in row) + "\n")


def _qmean(Q: list[np.ndarray]) -> np.ndarray:
    """Equal-weight chordal mean of unit quaternion series (sign-aligned to the first)."""

    ref = Q[0]
    acc = np.zeros_like(ref)
    for q in Q:
        s = np.sign(np.sum(q * ref, axis=1, keepdims=True))
        s[s == 0] = 1
        acc += s * q
    return acc / np.linalg.norm(acc, axis=1, keepdims=True)


def direct_bout(b, cond: str = "DIRECT_SSA_RSS", mounting: str | None = None, write: bool = True) -> dict:
    fallbacks: list = []
    tabs, offs, T = bout_tables(b, cond, fallbacks, mounting)
    per_body: dict[str, list] = {}
    for lab, q in tabs.items():
        body, C = offs[lab]
        R_GB = np.einsum("tij,kj->tik", rot.q_to_R(q), C)          # R_GS C^T
        per_body.setdefault(body, []).append(rot.R_to_q(R_GB))
    RB = {body: rot.q_to_R(_qmean(qs)) for body, qs in per_body.items()}
    cols, diag = {}, {"bout_id": b.bout_id, "n_samples": T, "bodies": {k: len(v) for k, v in per_body.items()}}
    for s in ("r", "l"):
        for j, (prox, dist, coords) in jointkin.JOINTS.items():
            P, D = prox.format(s=s), dist.format(s=s)
            names = [c.format(s=s) for c in coords]
            if P not in RB or D not in RB:
                continue
            Mrel = np.einsum("tji,tjk->tik", RB[P], RB[D])
            if j == "hip":
                ang = jointkin.hip_angles(Mrel, s)
                for k, n in enumerate(names):
                    cols[n] = ang[:, k]
            else:
                q, resid, edge = jointkin.path_angle(Mrel, j, s)
                cols[names[0]] = q
                diag[f"{names[0]}_offpath_median_deg"] = float(np.median(resid))
                diag[f"{names[0]}_offpath_p95_deg"] = float(np.percentile(resid, 95))
                diag[f"{names[0]}_grid_edge_frac"] = float(edge.mean())
    if write:
        write_mot(RESULTS / "joint_angles" / b.bout_id / cond / "direct_joint_angles.mot", np.arange(T) / 100.0, cols,
                  "direct_relative_rotation")
    diag["fallbacks"] = fallbacks
    return diag


def run_direct() -> dict:
    rows = [direct_bout(b) for _, b in eval_bouts().iterrows()]
    write_json(RESULTS / "direct_diagnostics.json", rows)
    flat = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows])
    flat.to_csv(RESULTS / "direct_offpath_residuals.csv", index=False)
    return {"bouts": len(rows), "fallbacks": sum(len(r["fallbacks"]) for r in rows)}


def build_and_ik(workers: int = 31, cond: str = "IK_SSA_RSS") -> dict:
    from rgv.opensense import build_model, write_orientation_sto

    jobs, mats, fallbacks = [], {}, []
    for _, b in eval_bouts().iterrows():
        tabs, offs, T = bout_tables(b, cond, fallbacks)
        for lab, (body, C) in offs.items():
            mats.setdefault(b.session_id, {})[lab] = C.tolist()
        sids = cache.bout_sensors(b)
        w = {ik_label(s): wt for s, wt in body_weights(sids).items()}
        mdl = PROCESSED / b.session_id / f"model_{cond}.osim"
        if not mdl.exists():
            build_model(offs, mdl)
        sto = PROCESSED / b.session_id / b.bout_id / f"orientations_{cond}.sto"
        if not sto.exists():
            write_orientation_sto(sto, np.arange(T) / 100.0, tabs, 100.0)
        write_json(PROCESSED / b.session_id / b.bout_id / "ik_sensor_set.json", {"sensors": sids, "weights": w})
        od = RESULTS / "joint_angles" / b.bout_id / cond
        if any(od.glob("*.mot")):
            continue
        jobs.append((b.bout_id, cond, str(mdl), str(sto), w, float((T - 1) / 100.0), str(od), float(config()["ik"]["accuracy"])))
    write_json(RESULTS / f"mountings_{cond}.json", {"convention": "C = R_BS (columns: sensor axes in body coords)",
                                                   "fallbacks_to_nominal": fallbacks, "sessions": mats})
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
    return {"jobs": len(jobs), "done": len(rt), "failed": failed, "fallbacks": len(fallbacks)}


def _ik_job(args):
    bout_id, cond, model, sto, w, t_end, od, acc = args
    activate()
    from rgv.opensense import run_ik

    t0 = time.perf_counter()
    tab = run_ik(Path(model), Path(sto), Path(od), w, (0.0, t_end), acc)
    return {"bout_id": bout_id, "condition": cond, "runtime_s": time.perf_counter() - t0, "mot": tab["mot_path"]}


def consistency_checks() -> dict:
    """Implementation identities (template-free):
    (a) with C = C_nom the table builder reproduces the original P2 orientation .sto (same SSA input);
    (b) the direct method applied to OpenSense's own IK body poses: IK coordinates -> model body orientations ->
        direct decomposition returns the IK coordinates (checks the frame / sign conventions end to end)."""

    from rgvr.attitude import read_orientation_sto

    out = {}
    b = eval_bouts().iloc[0]
    sto = ORIG_RESULTS.parent / "processed" / b.session_id / b.bout_id
    for name, qk, uk, lab_out in (("orientations_ssa.sto", "q_ssa", "up_ssa", "P2"), ("orientations_raw.sto", "q_p1", "up_raw", "P1")):
        if not (sto / name).exists():
            continue
        orig = read_orientation_sto(sto / name)
        devs = []
        for sid in cache.bout_sensors(b):
            lab = ik_label(sid)
            if lab in orig:
                d = cache.load(b.bout_id, sid)
                q = table(d[qk], d[uk], c_nom(sid))
                n = min(len(q), len(orig[lab]))
                devs.append(float(np.max(rot.q_angle_deg(q[:n], orig[lab][:n]))))
        out[f"a_nominal_table_vs_original_{lab_out}_sto_max_deg"] = max(devs) if devs else None
    # (b) end-to-end: IK coordinates of IK_SSA_RSS -> model FK -> direct decomposition
    p = mot_path(b.bout_id, "IK_SSA_RSS")
    if p is not None:
        from rgv import opensense as os_

        tab = os_.read_mot(p)
        Mdl = jointkin._Model()
        idx = np.linspace(0, len(tab["time"]) - 1, 60).astype(int)
        errs = {}
        for s in ("r", "l"):
            for j, (prox, dist, coords) in jointkin.JOINTS.items():
                P, D = prox.format(s=s), dist.format(s=s)
                names = [c.format(s=s) for c in coords]
                if any(n not in tab["columns"] for n in names):
                    continue
                allc = [c for c in tab["columns"] if c not in ("pelvis_tx", "pelvis_ty", "pelvis_tz")]
                Ms, truth = [], []
                for i in idx:
                    cv = {c: np.radians(tab["columns"][c][i]) for c in allc}
                    Ms.append(Mdl.rel(cv, P, D))
                    truth.append([tab["columns"][n][i] for n in names])
                Ms, truth = np.stack(Ms), np.asarray(truth)
                est = jointkin.hip_angles(Ms, s) if j == "hip" else jointkin.path_angle(Ms, j, s)[0][:, None]
                errs[f"{j}_{s}"] = float(np.abs(est - truth).max())
        out["b_direct_on_IK_poses_max_err_deg"] = errs
    # (c) off-path residual reference: same direct method with nominal frames (template-free, not a condition)
    ref = [direct_bout(bb, mounting="NOM", write=False) for _, bb in eval_bouts().iterrows()]
    rr = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in ref])
    rr.to_csv(RESULTS.parent / "diagnostics" / "direct_offpath_residuals_nominal_frames.csv", index=False)
    rs = pd.read_csv(RESULTS / "direct_offpath_residuals.csv")
    out["c_offpath_median_deg"] = {c.replace("_offpath_median_deg", ""): {"RSS_K": float(rs[c].median()), "NOM": float(rr[c].median())}
                                   for c in rs.columns if c.endswith("_offpath_median_deg")}
    write_json(RESULTS.parent / "diagnostics" / "implementation_checks.json", out)
    return out
