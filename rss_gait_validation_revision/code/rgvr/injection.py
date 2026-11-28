"""Step 7: zero-injection / known-offset tests for every mounting estimator, plus an adapter (algebraic) test.

Known-offset test (as the original misalign.py, extended to all estimators): the calibration bout's body motion is
DEFINED by the nominal mounting (truth := C_nom for the real data); a synthetic sensor with mounting C* = E C_nom
reads  w* = C*^T C_nom w,  a* = C*^T C_nom a,  dR* = C*^T (C_nom dR C_nom^T) C*.  Each estimator is re-run on the
synthetic data (partner sensors unchanged) and scored with e_C = angle(C_hat, C*) and the equivariance deviation
angle(C_hat(m) C*^T, C_hat(0) C_nom^T)  (0 = the estimate follows the injected rotation exactly).
  * e_C at m = 0 is the estimator's bias relative to the nominal frame on real motion (not an error vs truth).
  * Axis-only estimators cannot see rotations about the flexion axis (twist): equivariance deviation = m for
    injections about body z is the expected, honest non-identifiability, not a bug.
Adapter test: synthetic INDEPENDENT sources decoded exactly by the repository decoder, mixed by a known rotation M;
RSS (same settings) should then recover M up to the exact Klein symmetry -- separates adapter/optimiser errors from
estimator bias on real (non-independent) motion.
"""

from __future__ import annotations

import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import cache
from .paths import DIAG, ORIG_MANIFESTS, PROCESSED, activate, orig_config, read_json, write_json

activate()
from rgv import assign, rot, rssfit  # noqa: E402
from rgv.orient import stance_up  # noqa: E402
from rgv.register import BY_SID, c_nom  # noqa: E402

AXES = {"x": [1, 0, 0], "z": [0, 0, 1], "oblique": [1, 1, 1]}
MAGS = [10, 30]
PARTNER = {"femur": ("tibia", "knee", "parent"), "tibia": ("femur", "knee", "child"), "calcn": ("tibia", "ankle", "child")}


def _klein_select(fits, C):
    from .symmetry import KLEIN, PERMS

    best, kb = None, None
    for k, f in enumerate(fits):
        A = np.asarray(f["A"])
        th = [float(rot.geodesic_deg(PERMS[i] @ A)) for i in KLEIN]
        i = int(np.argmin(th))
        if th[i] <= 90.0 and (best is None or f["best_loss"] < best):
            best, kb = f["best_loss"], PERMS[KLEIN[i]] @ A @ C
    return kb


def _job(args):
    sess, sid, bout, cycles, partners, axes = args
    import torch

    torch.set_num_threads(1)
    activate()
    from . import functional as F

    cfg = orig_config()
    d = cache.load(bout, sid)
    C = c_nom(sid)
    body = BY_SID[sid].body
    kind = body.split("_")[0]
    mB = F.model_axis_for(body, axes) if kind != "pelvis" else None
    X = C @ d["c_ssa"]
    pdat = {p: cache.load(bout, p) for p in partners}
    rows, ref = [], {}
    conds = [("none", 0)] + [(a, m) for a in AXES for m in MAGS]
    for ax, m in conds:
        E = np.eye(3) if m == 0 else rot.axis_angle_R(AXES[ax], np.radians(m))
        Cs = E @ C
        Rsens = Cs.T @ C                                   # nominal-sensor coords -> synthetic-sensor coords
        g = (Rsens @ d["gyro_dps"].T).T
        acc = (Rsens @ d["acc"].T).T
        est = {}
        # ---- RSS chain (original estimator + variants)
        fits = rssfit.fit_restarts(E.T @ X, cfg["rss"], int(cfg["rss"]["n_restarts"]), int(cfg["rss"]["restart_seed"]))
        b = rssfit.select(fits)
        A = np.asarray(fits[b]["A"])
        amps = assign.cycle_amplitudes(fits[b]["source_angles"], cycles) if cycles else None
        adm = float(cfg["assignment"]["admissible_max_deg"])
        est["AMP"] = np.asarray(assign.choose(A, body, amps, "amplitude", adm)["P"]) @ A @ C
        est["NOMR"] = np.asarray(assign.choose(A, body, amps, "nominal", adm)["P"]) @ A @ C
        kb = _klein_select(fits, C)
        if kb is not None:
            est["RSS_K"] = kb
        if mB is not None:
            k_near = int(np.argmax(np.abs(A @ mB)))
            est["RSS_FA"] = F.min_corr(C, A[k_near], mB)
            if amps is not None:
                est["RSS_FA_AMP"] = F.min_corr(C, A[int(np.argmax(np.median(amps, axis=0)))], mB)
            # ---- functional estimators (no RSS)
            jp, _ = F.pca_axis(g, C.T @ mB)
            est["FA_PCA"] = F.min_corr(C, C @ jp, mB)
            if partners:
                pk, joint, role = PARTNER[kind]
                p = partners[0]
                side = body.split("_")[1]
                if role == "parent":   # this sensor is the parent of the joint (femur in the knee)
                    h = F.hinge(g, pdat[p]["gyro_dps"], C.T @ axes[f"{joint}_{side}_in_parent"], c_nom(p).T @ axes[f"{joint}_{side}_in_child"], n_starts=3)
                    j = h["j_parent"]
                else:
                    h = F.hinge(pdat[p]["gyro_dps"], g, c_nom(p).T @ axes[f"{joint}_{side}_in_parent"], C.T @ axes[f"{joint}_{side}_in_child"], n_starts=3)
                    j = h["j_child"]
                est["FA_HINGE"] = F.min_corr(C, C @ j, mB)
                if kind == "calcn":
                    up, _ = stance_up(acc, g)
                    if up is not None:
                        Ct = [F.triad(np.array([0.0, 1.0, 0.0]), mB, up, sg * j) for sg in (1.0, -1.0)]
                        est["FA_HINGE_G"] = min(Ct, key=lambda Z: float(rot.geodesic_deg(Z, C)))
                        est["FOOT_G"] = rot.minimal_rotation(C @ up, np.array([0.0, 1.0, 0.0])) @ C
        for meth, Ch in est.items():
            if m == 0:
                ref[meth] = Ch
            rows.append({"session_id": sess, "sid": sid, "body": body, "axis": ax, "magnitude_deg": m, "method": meth,
                         "e_C_deg": float(rot.geodesic_deg(Ch, Cs)), "nominal_error_deg": float(m),
                         "equivariance_dev_deg": float(rot.geodesic_deg(Ch @ Cs.T, ref[meth] @ C.T)) if meth in ref else np.nan,
                         "restart_spread_klein_median_deg": float(np.median(_spread_klein(fits, b)))})
    return rows


def _spread_klein(fits, b):
    from .symmetry import KLEIN, PERMS

    Ab = np.asarray(fits[b]["A"])
    return [min(float(rot.geodesic_deg(PERMS[i] @ np.asarray(f["A"]), Ab)) for i in KLEIN) for f in fits]


def adapter_test(n_restarts: int = 10) -> pd.DataFrame:
    """Synthetic independent sources (exactly decodable), known mixing M; does RSS + adapter recover M?"""

    from rss.model import quaternions_to_integrated_body_angles

    from .symmetry import KLEIN, PERMS, zyx_quaternion

    cfg = orig_config()
    rows = []
    t = np.arange(3000) / 100.0
    rng = np.random.default_rng(11)
    for case in range(6):
        amps = np.radians([8.0, 10.0, 40.0])
        th = np.vstack([amps[0] * np.sin(2 * np.pi * 1.9 * t + 0.4) + 0.2 * amps[0] * rng.standard_normal(len(t)),
                        amps[1] * np.sin(2 * np.pi * 1.1 * t + 1.3) + 0.2 * amps[1] * rng.standard_normal(len(t)),
                        amps[2] * np.sin(2 * np.pi * 0.93 * t)])
        th -= th[:, :1]
        q = zyx_quaternion(th)
        M = rot.axis_angle_R(rng.standard_normal(3), np.radians([5, 10, 20, 30, 45, 60][case]))
        qo = np.column_stack([q[:, 0], (M.T @ q[:, 1:].T).T])
        X = quaternions_to_integrated_body_angles(qo)
        fits = rssfit.fit_restarts(X, cfg["rss"], n_restarts, int(cfg["rss"]["restart_seed"]))
        b = rssfit.select(fits)
        A = np.asarray(fits[b]["A"])
        rows.append({"case": case, "mixing_angle_deg": float(rot.geodesic_deg(M)), "selected_loss": fits[b]["best_loss"],
                     "err_mod_klein_deg": min(float(rot.geodesic_deg(PERMS[i] @ A, M)) for i in KLEIN),
                     "err_mod_24_deg": min(float(rot.geodesic_deg(P @ A, M)) for P in PERMS),
                     "n_restarts_within_1deg_mod_klein": int(sum(min(float(rot.geodesic_deg(PERMS[i] @ np.asarray(f["A"]), M)) for i in KLEIN) < 1.0 for f in fits)),
                     "loss_at_truth": None})
    df = pd.DataFrame(rows)
    df.to_csv(DIAG / "adapter_test_synthetic.csv", index=False)
    return df


def run(workers: int = 32) -> dict:
    from . import functional as F

    axes = F.model_axes()
    split = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    evdf = pd.read_csv(ORIG_MANIFESTS / "gait_events.csv")
    jobs = []
    for _, cal in split[split.role == "calibration"].iterrows():
        sids = cache.session_sensors(cal.session_id)
        sids = [s for s in sids if cache.path(cal.bout_id, s).exists()]
        for sid in sids:
            body = BY_SID[sid].body
            kind = body.split("_")[0]
            side = body.split("_")[1] if "_" in body else "l"
            e = evdf[(evdf.bout_id == cal.bout_id) & (evdf.side == side) & evdf.accepted]
            cyc = list(zip(e.hs_start.astype(int), e.hs_end.astype(int)))
            partners = []
            if kind in PARTNER:
                pk = PARTNER[kind][0]
                partners = [s for s in sids if BY_SID[s].body == f"{pk}_{side}"][:1]
            jobs.append((cal.session_id, sid, cal.bout_id, cyc, partners, axes))
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for f in as_completed(futs):
            try:
                rows += f.result()
            except Exception:
                print(traceback.format_exc())
    df = pd.DataFrame(rows)
    df.to_csv(DIAG / "known_offset_all_estimators.csv", index=False)
    s = df.groupby(["method", "axis", "magnitude_deg"]).agg(e_C_median=("e_C_deg", "median"),
                                                            equiv_dev_median=("equivariance_dev_deg", "median"),
                                                            n=("e_C_deg", "size")).reset_index()
    s.to_csv(DIAG / "known_offset_summary.csv", index=False)
    ad = adapter_test()
    out = {"jobs": len(jobs), "rows": len(df),
           "zero_injection_eC_median_by_method": df[df.magnitude_deg == 0].groupby("method").e_C_deg.median().round(2).to_dict(),
           "equiv_dev_median_by_method_axis_30deg": s[s.magnitude_deg == 30].set_index(["method", "axis"]).equiv_dev_median.round(2).unstack().to_dict("index"),
           "adapter_test": ad.round(4).to_dict("records")}
    write_json(DIAG / "known_offset.json", out)
    return out
