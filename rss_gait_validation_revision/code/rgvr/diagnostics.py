"""Step 7 diagnostics that do not need the optical template.

duplicates():  two IMUs on the same rigid segment must satisfy w_a = R_ab w_b with a CONSTANT R_ab = C_a^T C_b.
  R_ab is identifiable from gyro data alone (Kabsch on 5 Hz low-passed rates), so it is an independent check of
  the RELATIVE part of every mounting estimate (nominal, RSS assignments, functional axes) -- a mounting-recovery
  test that does not rely on any template.  Also reports the rigidity residual and its bout-to-bout variability,
  and the pre-IK body-orientation disagreement between the two IMUs under each mounting.
limits_and_offsets():  coordinate-limit contact, flattened cycles and per-bout offsets from the IK outputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import cache
from .attitude import table
from .functional import lowpass
from .paths import DIAG, ORIG_MANIFESTS, PROCESSED, RESULTS, activate, read_json, write_json

activate()
from rgv import rot  # noqa: E402
from rgv.register import BY_SID, c_nom  # noqa: E402

PAIRS = [("3.2", "3.1"), ("1.2", "1.1"), ("8.3", "8.2"), ("10.3", "10.2")]


def kabsch(a: np.ndarray, b: np.ndarray):
    """R minimising |a - R b|; returns R and the relative residual."""

    H = b.T @ a
    U, s, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    r = a - (R @ b.T).T
    return R, float(np.sqrt((r ** 2).sum(1).mean() / (a ** 2).sum(1).mean()))


def mountings(sess: str) -> dict[str, dict[str, np.ndarray]]:
    """method -> sid -> C for every method that defines a per-sensor mounting."""

    fm = read_json(PROCESSED / "functional_matrices.json")["sessions"].get(sess, {})
    rk = pd.read_csv(DIAG / "restart_reanalysis.csv", dtype={"sid": str})
    out: dict[str, dict] = {}
    for sid, rec in fm.items():
        out.setdefault("NOM", {})[sid] = np.asarray(rec["C_nom"])
        if "C_hat_primary" in rec:
            out.setdefault("AMP", {})[sid] = np.asarray(rec["C_hat_primary"])
            out.setdefault("NOMR", {})[sid] = np.asarray(rec["C_hat_sensitivity"])
        for m in ("FA_PCA", "FA_HINGE", "FA_HINGE_G", "RSS_FA", "RSS_FA_AMP", "FOOT_G"):
            if m in rec and "C" in rec[m]:
                out.setdefault(m, {})[sid] = np.asarray(rec[m]["C"])
        k = rk[(rk.session_id == sess) & (rk.sid == sid)]
        if len(k) and isinstance(k.C_klein_rssK.iloc[0], str):
            out.setdefault("RSS_K", {})[sid] = np.asarray(eval(k.C_klein_rssK.iloc[0]))
    return out


def duplicates() -> dict:
    split = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    rows, orient_rows = [], []
    for _, b in split[split.role.isin(["calibration", "evaluation"])].iterrows():
        sids = set(cache.bout_sensors(b))
        M = mountings(b.session_id)
        for a, c in PAIRS:
            if a not in sids or c not in sids:
                continue
            da, dc = cache.load(b.bout_id, a), cache.load(b.bout_id, c)
            ga, gc = lowpass(da["gyro_dps"]), lowpass(dc["gyro_dps"])
            R, res = kabsch(ga, gc)
            _, res_raw = kabsch(da["gyro_dps"], dc["gyro_dps"])
            rec = {"bout_id": b.bout_id, "session_id": b.session_id, "role": b.role, "pair": f"{a}/{c}",
                   "body": BY_SID[a].body, "measured_R_ab": R.round(5).tolist(),
                   "measured_angle_deg": float(rot.geodesic_deg(R)), "rigidity_residual_5Hz": res,
                   "rigidity_residual_raw": res_raw}
            for m, Cs in M.items():
                if a in Cs and c in Cs:
                    Rm = Cs[a].T @ Cs[c]
                    rec[f"err_{m}_deg"] = float(rot.geodesic_deg(Rm, R))
            rows.append(rec)
            if b.role == "evaluation":
                # pre-IK body orientation disagreement (mount-consistent zero-heading tables, H0)
                for m, Cs in M.items():
                    if a in Cs and c in Cs:
                        Ta = table(da["q_ssa"], da["up_ssa"], Cs[a])
                        Tc = table(dc["q_ssa"], dc["up_ssa"], Cs[c])
                        Ba = np.einsum("tij,kj->tik", rot.q_to_R(Ta), Cs[a])
                        Bc = np.einsum("tij,kj->tik", rot.q_to_R(Tc), Cs[c])
                        ang = rot.geodesic_deg(np.einsum("tji,tjk->tik", Ba, Bc))
                        orient_rows.append({"bout_id": b.bout_id, "pair": f"{a}/{c}", "method": m,
                                            "body_orientation_disagreement_median_deg": float(np.median(ang)),
                                            "p95_deg": float(np.percentile(ang, 95))})
    df = pd.DataFrame(rows)
    df.to_csv(DIAG / "duplicate_imu_agreement.csv", index=False)
    od = pd.DataFrame(orient_rows)
    od.to_csv(DIAG / "duplicate_body_orientation_disagreement.csv", index=False)
    # bout-to-bout stability of the measured relative rotation within a session
    stab = []
    for (sess, pair), g in df.groupby(["session_id", "pair"]):
        Rs = [np.asarray(x) for x in g.measured_R_ab]
        Rc = Rs[0]
        stab.append({"session_id": sess, "pair": pair, "n_bouts": len(Rs),
                     "max_dev_from_calibration_deg": float(max(rot.geodesic_deg(R, Rc) for R in Rs))})
    stab = pd.DataFrame(stab)
    stab.to_csv(DIAG / "duplicate_relative_rotation_stability.csv", index=False)
    cal = df[df.role == "calibration"]
    errs = {c[4:-4]: float(cal[c].median()) for c in cal.columns if c.startswith("err_")}
    out = {"n_pairs_calibration": int(len(cal)),
           "measured_relative_angle_median_deg": float(cal.measured_angle_deg.median()),
           "rigidity_residual_5Hz_median": float(cal.rigidity_residual_5Hz.median()),
           "rigidity_residual_raw_median": float(cal.rigidity_residual_raw.median()),
           "median_error_vs_measured_by_method_deg": errs,
           "relative_rotation_bout_stability_max_deg_median": float(stab.max_dev_from_calibration_deg.median()),
           "pre_IK_body_disagreement_median_by_method_deg": od.groupby("method").body_orientation_disagreement_median_deg.median().round(2).to_dict()}
    write_json(DIAG / "duplicates.json", out)
    return out


# --------------------------------------------------------------------------------------------- IK outputs
def limits_and_offsets() -> dict:
    from rgv import opensense as os_

    from .revised import BRANCHES, mot_path

    ranges = read_json(DIAG / "model_audit.json")["coordinate_ranges"]
    split = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    rows = []
    for _, b in split[split.role == "evaluation"].iterrows():
        for br in BRANCHES:
            p = mot_path(b.bout_id, br)
            if p is None:
                continue
            tab = os_.read_mot(p)
            for coord, rg in ranges.items():
                y = os_.coordinate_deg(tab, coord)
                if not np.isfinite(y).any() or np.nanstd(y) == 0 and np.allclose(y, 0):
                    continue
                at_lo = np.mean(y <= rg["min_deg"] + 0.5)
                at_hi = np.mean(y >= rg["max_deg"] - 0.5)
                rows.append({"bout_id": b.bout_id, "session_id": b.session_id, "branch": br, "coordinate": coord,
                             "frac_at_lower_limit": float(at_lo), "frac_at_upper_limit": float(at_hi),
                             "frac_at_any_limit": float(at_lo + at_hi), "bout_mean_deg": float(np.nanmean(y)),
                             "bout_sd_deg": float(np.nanstd(y))})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "coordinate_limit_contact.csv", index=False)
    lim = df.groupby(["branch", "coordinate"]).frac_at_any_limit.mean().unstack().round(3)
    lim.to_csv(RESULTS / "coordinate_limit_contact_summary.csv")
    off = df.groupby(["branch", "session_id", "coordinate"]).bout_mean_deg.agg(["mean", "std", "count"]).reset_index()
    off.to_csv(RESULTS / "per_bout_offsets.csv", index=False)
    return {"rows": len(df), "branches": sorted(df.branch.unique())}
