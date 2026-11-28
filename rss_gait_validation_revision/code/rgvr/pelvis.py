"""Step 3 (IMU-only part): does the pelvis calibration motion support a full 3D mounting correction?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import DIAG, ORIG_PROCESSED, activate, read_json, write_json

activate()
from rgv import rot  # noqa: E402


def run() -> dict:
    rk = pd.read_csv(DIAG / "restart_reanalysis.csv", dtype={"sid": str})
    sym = pd.read_csv(DIAG / "symmetry_real_selected_summary.csv", dtype={"sid": str})
    rows = []
    for p in sorted((ORIG_PROCESSED / "rss").glob("*__ssa.json")):
        r = read_json(p)
        ex = np.asarray(r["excitation_eig_deg2"])
        k = rk[(rk.session_id == r["session_id"]) & (rk.sid == r["sid"])].iloc[0]
        s = sym[(sym.session_id == r["session_id"]) & (sym.sid == r["sid"]) & (sym.variant == "ssa")].iloc[0]
        rows.append({"session_id": r["session_id"], "sid": r["sid"], "body": r["body"],
                     "excitation_sd_deg": np.sqrt(np.maximum(ex, 0)).round(2).tolist(),
                     "excitation_ratio_2nd_to_1st": float(ex[1] / ex[0]), "excitation_ratio_3rd_to_1st": float(ex[2] / ex[0]),
                     "correction_primary_deg": float(r["C_hat_primary_angle_from_nominal_deg"]),
                     "selected_loss": float(s.recomputed_loss_A), "loss_of_applied_PA": float(s.loss_primary_PA),
                     "restart_spread_klein_median_deg": float(k.spreadKlein_median_deg),
                     "n_loss_equivalent_restarts": int(k.n_loss_equivalent),
                     "loss_equivalent_correction_spread_deg": float(k.loss_equiv_C_spread_max_deg)})
    df = pd.DataFrame(rows)
    df.to_csv(DIAG / "pelvis_identifiability.csv", index=False)
    df["kind"] = df.body.str.replace("_[lr]$", "", regex=True)
    df["exc_sd_1"] = df.excitation_sd_deg.str[0]
    df["exc_sd_3"] = df.excitation_sd_deg.str[2]
    g = df.groupby("kind").agg(exc_sd_1st=("exc_sd_1", "median"), exc_sd_3rd=("exc_sd_3", "median"),
                               correction=("correction_primary_deg", "median"),
                               spread_klein=("restart_spread_klein_median_deg", "median"),
                               n_equiv=("n_loss_equivalent_restarts", "median"),
                               equiv_spread=("loss_equivalent_correction_spread_deg", "median"),
                               loss_applied=("loss_of_applied_PA", "median")).round(3)
    out = {"by_body": g.to_dict("index"), "pelvis_rows": df[df.kind == "pelvis"].drop(columns=["kind"]).to_dict("records")}
    write_json(DIAG / "pelvis_identifiability.json", out)
    return out
