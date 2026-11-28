"""Step 2: does the implemented RSS loss have the 24-fold signed-permutation symmetry the original report assumed?

The repository RSS (observer model 'integrated_body_rotation') evaluates a candidate A as
    q(t)       = integrated_body_angles_to_quaternions(channels)            (scalar-first, relative to t0)
    v_src(t)   = A q_vec(t);   q_src = normalise([q_w, v_src]),  w >= 0
    theta(t)   = fixed-order decoder (atan2 / asin / atan2 = intrinsic Z-Y-X Euler angles of q_src)
    L(A)       = lagged_cross_correlation_loss(theta, lags) (+ orthogonality term, weight 0 for so3)
A signed permutation P changes q_src to [q_w, P v_src], i.e. conjugates the source rotation by P.  Conjugation by the
four 180-degree rotations about the source axes (diag(1,1,1), diag(-1,-1,1), diag(-1,1,-1), diag(1,-1,-1)) maps the
Z-Y-X angles to sign-flipped copies, so L is exactly invariant under that Klein four-group.  The other 20 elements
re-order the axes inside a FIXED decoding order and are NOT expected to merely re-order the angle signals.
This module measures L(PA) for all 24 P on synthetic known rotations and on every stored fitted A (all restarts).
"""

from __future__ import annotations

import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .paths import DIAG, ORIG_MANIFESTS, ORIG_PROCESSED, REPO, activate, orig_config, write_json

activate()
from rgv import io_inhouse as io, orient, rot  # noqa: E402
from rgv.register import BY_SID, c_nom  # noqa: E402

PERMS = rot.proper_signed_permutations()
KLEIN = [i for i, P in enumerate(PERMS) if np.allclose(np.abs(P), np.eye(3))]


def decoder_inputs(channels: np.ndarray):
    from rss.model import integrated_body_angles_to_quaternions

    q = integrated_body_angles_to_quaternions(np.asarray(channels, float))
    return q[:, 0], q[:, 1:].T


def source_angles(A: np.ndarray, scalar: np.ndarray, vector: np.ndarray) -> np.ndarray:
    import torch
    from rss.model import decode_scalar_and_vector_torch

    s = torch.tensor(scalar, dtype=torch.float64)
    v = torch.tensor(np.asarray(A, float) @ vector, dtype=torch.float64)
    ang, _ = decode_scalar_and_vector_torch(s, v, eps=1e-12)
    return ang.numpy()


def loss(A: np.ndarray, scalar: np.ndarray, vector: np.ndarray, lags=(0,)) -> float:
    import torch
    from rss.solver import compute_rss_loss

    ang = source_angles(A, scalar, vector)
    tot, _ = compute_rss_loss(torch.tensor(ang), tuple(lags), recovery_matrix=torch.tensor(np.asarray(A, float)),
                              loss_type="lagged_cross_correlation", orthogonality_weight=0.0)
    return float(tot)


def perm_losses(A, scalar, vector, lags=(0,)) -> np.ndarray:
    return np.array([loss(P @ A, scalar, vector, lags) for P in PERMS])


def angle_reorder_dev(A, scalar, vector) -> np.ndarray:
    """For each P: max |theta(PA) - P_abs-reordered/sign-flipped theta(A)| in degrees (0 = pure re-ordering)."""

    th = source_angles(A, scalar, vector)
    out = []
    for P in PERMS:
        thp = source_angles(P @ A, scalar, vector)
        cand = P @ th  # what a pure signed re-ordering would give
        out.append(float(np.degrees(np.max(np.minimum(np.abs(thp - cand), np.abs(thp + cand))))))
    return np.array(out)


# ------------------------------------------------------------------------------------------------ synthetic
def zyx_quaternion(theta: np.ndarray) -> np.ndarray:
    """Quaternion whose repository decoder output is exactly theta (3, T): R = Rz(t3) Ry(t2) Rx(t1)."""

    t1, t2, t3 = theta
    c1, s1 = np.cos(t1 / 2), np.sin(t1 / 2)
    c2, s2 = np.cos(t2 / 2), np.sin(t2 / 2)
    c3, s3 = np.cos(t3 / 2), np.sin(t3 / 2)
    w = c3 * c2 * c1 + s3 * s2 * s1
    x = c3 * c2 * s1 - s3 * s2 * c1
    y = c3 * s2 * c1 + s3 * c2 * s1
    z = s3 * c2 * c1 - c3 * s2 * s1
    q = np.stack([w, x, y, z], axis=1)
    return np.where(q[:, :1] < 0, -q, q)


def synthetic(seed: int = 7) -> pd.DataFrame:
    """Independent source angles with gait-like amplitudes; observer = basis change M; truth A* = M (so the
    observed vector part is M^T v_src).  Reports L(P A*) for the 24 P and two amplitude regimes."""

    from rss.model import quaternions_to_integrated_body_angles

    rng = np.random.default_rng(seed)
    fs, T = 100.0, 3000
    t = np.arange(T) / fs
    rows = []
    for regime, amps in (("gait_like_40_10_8deg", (8.0, 10.0, 40.0)), ("small_5_4_3deg", (3.0, 4.0, 5.0)),
                         ("large_60_25_20deg", (20.0, 25.0, 60.0))):
        th = np.vstack([
            np.radians(amps[0]) * np.sin(2 * np.pi * 1.9 * t + 0.4) + np.radians(amps[0]) * 0.2 * rng.standard_normal(T),
            np.radians(amps[1]) * np.sin(2 * np.pi * 1.1 * t + 1.3) + np.radians(amps[1]) * 0.2 * rng.standard_normal(T),
            np.radians(amps[2]) * np.sin(2 * np.pi * 0.93 * t),
        ])
        th -= th[:, :1]  # relative to t0 like the real channels
        q_src = zyx_quaternion(th)
        for mname, M in (("identity", np.eye(3)), ("random", rot.random_rotation(seed + 1))):
            q_obs = np.column_stack([q_src[:, 0], (M.T @ q_src[:, 1:].T).T])
            chans = quaternions_to_integrated_body_angles(q_obs)
            sc, ve = decoder_inputs(chans)
            Ls = perm_losses(M, sc, ve)
            dev = angle_reorder_dev(M, sc, ve)
            for i, P in enumerate(PERMS):
                rows.append({"regime": regime, "mixing": mname, "perm_index": i, "klein": i in KLEIN,
                             "P": P.astype(int).tolist(), "loss": Ls[i], "angle_reorder_dev_deg": dev[i]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ real data
def _job(args):
    sess, sid, path, variant, rss_json = args
    import torch

    torch.set_num_threads(1)
    activate()
    from rgv.paths import read_json

    cfg = orig_config()
    df = io.load(REPO / path)
    st = orient.process_sensor(df, sid, BY_SID[sid].device, cfg["ssa"])
    C = c_nom(sid)
    chans = C @ {"ssa": st.c_ssa, "raw": st.c_raw}[variant]
    sc, ve = decoder_inputs(chans)
    r = read_json(rss_json)
    rows = []
    for k, rr in enumerate(r["restarts"]):
        A = np.asarray(rr["A"])
        Ls = perm_losses(A, sc, ve)
        dev = angle_reorder_dev(A, sc, ve) if k == r["selected_restart"] else np.full(24, np.nan)
        for i in range(24):
            rows.append({"session_id": sess, "sid": sid, "body": BY_SID[sid].body, "variant": variant, "restart": k,
                         "selected": k == r["selected_restart"], "stored_best_loss": rr["best_loss"],
                         "perm_index": i, "klein": i in KLEIN, "loss": Ls[i], "angle_reorder_dev_deg": dev[i],
                         "is_primary_P": i == r["assignment_primary"]["index"] and k == r["selected_restart"],
                         "is_nominal_P": i == r["assignment_sensitivity"]["index"] and k == r["selected_restart"]})
    return rows


def run(workers: int = 40) -> dict:
    syn = synthetic()
    syn.to_csv(DIAG / "symmetry_synthetic.csv", index=False)
    split = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    jobs = []
    for _, cal in split[split.role == "calibration"].iterrows():
        for p in sorted((ORIG_PROCESSED / "rss").glob(f"{cal.session_id}__*__ssa.json")) + \
                sorted((ORIG_PROCESSED / "rss").glob(f"{cal.session_id}__*__raw.json")):
            _, sid, variant = p.stem.split("__")
            jobs.append((cal.session_id, sid, cal.path, variant, p))
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for f in as_completed(futs):
            try:
                rows += f.result()
            except Exception:
                print(traceback.format_exc())
    real = pd.DataFrame(rows)
    real.to_csv(DIAG / "symmetry_real_all_restarts.csv", index=False)
    return summarise(syn, real)


def summarise(syn: pd.DataFrame, real: pd.DataFrame) -> dict:
    out = {"klein_indices": KLEIN}
    s = {}
    for (reg, mix), g in syn.groupby(["regime", "mixing"]):
        L0 = g[g.perm_index == 0].loss.iloc[0] if (g.perm_index == 0).any() else np.nan
        s[f"{reg}/{mix}"] = {"loss_truth_identityP": float(g[g.perm_index == int(np.flatnonzero([np.allclose(P, np.eye(3)) for P in PERMS])[0])].loss.iloc[0]),
                             "klein_loss_range": [float(g[g.klein].loss.min()), float(g[g.klein].loss.max())],
                             "nonklein_loss_range": [float(g[~g.klein].loss.min()), float(g[~g.klein].loss.max())],
                             "nonklein_angle_reorder_dev_deg_max": float(g[~g.klein].angle_reorder_dev_deg.max()),
                             "klein_angle_reorder_dev_deg_max": float(g[g.klein].angle_reorder_dev_deg.max())}
    out["synthetic"] = s
    sel = real[real.selected]
    rep = []
    for (sess, sid, var), g in sel.groupby(["session_id", "sid", "variant"]):
        I = int(np.flatnonzero([np.allclose(P, np.eye(3)) for P in PERMS])[0])
        LA = float(g[g.perm_index == I].loss.iloc[0])
        Lp = float(g[g.is_primary_P].loss.iloc[0])
        Ln = float(g[g.is_nominal_P].loss.iloc[0])
        nk = g[~g.klein].loss
        rep.append({"session_id": sess, "sid": sid, "body": g.body.iloc[0], "variant": var,
                    "stored_best_loss": float(g.stored_best_loss.iloc[0]), "recomputed_loss_A": LA,
                    "recompute_abs_err": abs(LA - float(g.stored_best_loss.iloc[0])),
                    "klein_max_abs_dev": float(np.max(np.abs(g[g.klein].loss - LA))),
                    "loss_primary_PA": Lp, "loss_nominal_PA": Ln,
                    "nonklein_min": float(nk.min()), "nonklein_median": float(nk.median()), "nonklein_max": float(nk.max()),
                    "argmin_perm_is_klein": bool(g.loc[g.loss.idxmin(), "klein"]),
                    "primary_P_is_klein": bool(g[g.is_primary_P].klein.iloc[0]),
                    "ratio_primary_to_A": Lp / max(LA, 1e-15),
                    "nonklein_angle_reorder_dev_deg_median": float(g[~g.klein].angle_reorder_dev_deg.median())})
    rep = pd.DataFrame(rep)
    rep.to_csv(DIAG / "symmetry_real_selected_summary.csv", index=False)
    v = rep[rep.variant == "ssa"]
    out["real_ssa"] = {
        "n_fits": int(len(v)),
        "recompute_abs_err_max": float(v.recompute_abs_err.max()),
        "klein_max_abs_dev": float(v.klein_max_abs_dev.max()),
        "loss_A_median": float(v.recomputed_loss_A.median()),
        "loss_primary_PA_median": float(v.loss_primary_PA.median()),
        "nonklein_median_of_medians": float(v.nonklein_median.median()),
        "frac_primary_P_outside_klein": float(1 - v.primary_P_is_klein.mean()),
        "frac_primary_loss_gt_10x_A": float(np.mean(v.ratio_primary_to_A > 10)),
        "frac_argmin_klein": float(v.argmin_perm_is_klein.mean()),
        "nonklein_angle_reorder_dev_deg_median": float(v.nonklein_angle_reorder_dev_deg_median.median()),
    }
    write_json(DIAG / "symmetry_summary.json", out)
    return out


# ------------------------------------------------------------------------------------- restart re-analysis
def restart_reanalysis(loss_tol: float = 1e-4) -> dict:
    """Uses only the stored fits.  Restart spread modulo the exact (Klein) group vs modulo all 24 signed
    permutations; Klein-consistent corrections C_K = K A C_nom (the only assignments that keep the fitted RSS
    loss); size of the set of restarts that are loss-equivalent within loss_tol."""

    from rgv.paths import read_json

    rows, fits = [], []
    for p in sorted((ORIG_PROCESSED / "rss").glob("*__ssa.json")):
        r = read_json(p)
        C = np.asarray(r["C_nom"])
        b = r["selected_restart"]
        As = [np.asarray(x["A"]) for x in r["restarts"]]
        Ls = np.array([x["best_loss"] for x in r["restarts"]])
        Ab = As[b]

        def dist(A1, A2, idx):
            return min(float(rot.geodesic_deg(PERMS[i] @ A1, A2)) for i in idx)

        sp24 = [dist(A, Ab, range(24)) for A in As]
        spK = [dist(A, Ab, KLEIN) for A in As]
        CK, thK = [], []
        for A in As:
            th = [float(rot.geodesic_deg(PERMS[i] @ A)) for i in KLEIN]
            i = KLEIN[int(np.argmin(th))]
            CK.append(PERMS[i] @ A @ C)
            thK.append(min(th))
        eq = np.flatnonzero(Ls <= Ls.min() + loss_tol)
        eq_spread = [float(rot.geodesic_deg(CK[i], CK[b])) for i in eq]
        adm = [i for i in range(len(As)) if thK[i] <= 90.0]
        kb = int(adm[int(np.argmin(Ls[adm]))]) if adm else None
        chat = np.asarray(r["C_hat_primary"])
        fits.append({"session_id": r["session_id"], "sid": r["sid"], "body": r["body"], "selected_restart": b,
                     "spread24_median_deg": float(np.median(sp24)), "spreadKlein_median_deg": float(np.median(spK)),
                     "n_loss_equivalent": int(len(eq)), "loss_equiv_C_spread_max_deg": float(max(eq_spread)),
                     "theta_klein_selected_deg": thK[b], "selected_klein_admissible": thK[b] <= 90.0,
                     "n_klein_admissible_restarts": len(adm), "rssK_restart": kb,
                     "rssK_theta_deg": thK[kb] if kb is not None else np.nan,
                     "rssK_loss": float(Ls[kb]) if kb is not None else np.nan,
                     "rssK_vs_primary_chat_deg": float(rot.geodesic_deg(CK[kb], chat)) if kb is not None else np.nan,
                     "primary_theta_deg": float(r["C_hat_primary_angle_from_nominal_deg"]),
                     "C_klein_rssK": CK[kb].tolist() if kb is not None else None})
    df = pd.DataFrame(fits)
    df.to_csv(DIAG / "restart_reanalysis.csv", index=False)
    out = {"loss_tol": loss_tol,
           "spread24_median_of_medians_deg": float(df.spread24_median_deg.median()),
           "spreadKlein_median_of_medians_deg": float(df.spreadKlein_median_deg.median()),
           "n_loss_equivalent_median": float(df.n_loss_equivalent.median()),
           "loss_equiv_C_spread_max_median_deg": float(df.loss_equiv_C_spread_max_deg.median()),
           "frac_selected_klein_admissible": float(df.selected_klein_admissible.mean()),
           "rssK_theta_median_deg": float(df.rssK_theta_deg.median()),
           "primary_theta_median_deg": float(df.primary_theta_deg.median()),
           "by_body": df.groupby(df.body.str.replace("_[lr]$", "", regex=True)).agg(
               spreadKlein=("spreadKlein_median_deg", "median"), spread24=("spread24_median_deg", "median"),
               n_equiv=("n_loss_equivalent", "median"), equiv_spread=("loss_equiv_C_spread_max_deg", "median"),
               rssK_theta=("rssK_theta_deg", "median"), primary_theta=("primary_theta_deg", "median")).round(2).to_dict("index")}
    write_json(DIAG / "restart_reanalysis.json", out)
    return out
