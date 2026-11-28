"""Why the new RSS angles differ from the regular RSS method (original P3).  In-house data, identical cycles.

Step decomposition (each step changes ONE thing):
  P3   original: amplitude-rule mounting C_hat = P A C_nom, heading inherited from C_nom (H1)
  P3h  original: same C_hat, zero initial heading (H0)                          -> step 1 = heading
  IK_SSA_RSS     Klein-consistent C_K = K A C_nom, H0, same IK                 -> step 2 = assignment rule
  DIRECT_SSA_RSS same tables as IK_SSA_RSS, no IK                              -> step 3 = solver
P2 (nominal) is shown for reference.  Original outputs are read-only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .conditions import eval_bouts
from .paths import ORIG_MANIFESTS, ORIG_RESULTS, RESULTS, ROOT, activate, orig_config, read_json, write_json

activate()
from rgv import opensense as os_  # noqa: E402
from rgv import rot  # noqa: E402
from rgv.evaluate import cycle_metrics, normalise  # noqa: E402
from rgv.reference import template  # noqa: E402
from rgv.register import BY_SID  # noqa: E402
from rgvr.diagnostics import mountings  # noqa: E402

OUT = ROOT / "p3_comparison"
BRANCHES = ["P2", "P3", "P3h", "IK_SSA_RSS", "DIRECT_SSA_RSS"]
STEPS = [("P3", "P3h", "1 heading: inherited -> zero"), ("P3h", "IK_SSA_RSS", "2 assignment: amplitude rule -> Klein"),
         ("IK_SSA_RSS", "DIRECT_SSA_RSS", "3 solver: OpenSense IK -> direct"), ("P3", "IK_SSA_RSS", "1+2 total (IK)")]


def _mot(bout: str, br: str):
    if br in ("P2", "P3", "P3h"):
        root = ORIG_RESULTS / "ik" / bout / br
    else:
        root = RESULTS / "joint_angles" / bout / br
    m = [p for p in sorted(root.glob("*.mot")) if "rror" not in p.name]
    return os_.read_mot(m[-1]) if m else None


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    ev = orig_config()["evaluation"]
    evdf = pd.read_csv(ORIG_MANIFESTS / "gait_events.csv")
    ref = pd.read_csv(ORIG_MANIFESTS / "reference_template.csv")
    cm = pd.read_csv(RESULTS / "cycle_metrics.csv")
    keep = set(map(tuple, cm[cm.paired_complete_all][["bout_id", "side", "stride", "coordinate"]].drop_duplicates().values))
    coords = [f"{c}_{s}" for s in ev["sides"] for c in ev["scored_coordinates"]]
    curves, rows, wfc = [], [], {}
    for _, b in eval_bouts().iterrows():
        tabs = {br: _mot(b.bout_id, br) for br in BRANCHES}
        for side in ev["sides"]:
            acc = evdf[(evdf.bout_id == b.bout_id) & (evdf.side == side) & evdf.accepted]
            for coord in [c for c in coords if c.endswith("_" + side)]:
                g, _ = template(ref, coord)
                for _, cy in acc.iterrows():
                    if (b.bout_id, side, int(cy.stride), coord) not in keep:
                        continue
                    ys = {}
                    for br, tab in tabs.items():
                        if tab is None:
                            continue
                        ys[br] = normalise(None, os_.coordinate_deg(tab, coord), int(cy.hs_start), int(cy.hs_end), ev["phase_points"])
                    if len(ys) < len(BRANCHES) or any(not np.all(np.isfinite(v)) for v in ys.values()):
                        continue
                    for br, y in ys.items():
                        wfc.setdefault((b.participant, br, coord), []).append(y)
                        m = cycle_metrics(y, g, ev["flat_sd_threshold_deg"], ev["rom_ratio_min_reference_rom_deg"])
                        rows.append({"participant": b.participant, "bout_id": b.bout_id, "trial": int(b.trial), "side": side,
                                     "stride": int(cy.stride), "coordinate": coord, "branch": br, "r": m.get("r"),
                                     "rmse": m.get("rmse"), "bias": m.get("bias"), "rom": m.get("rom_imu")})
                    for a, c, lab in STEPS:
                        d = ys[c] - ys[a]
                        curves.append({"participant": b.participant, "coordinate": coord, "step": lab,
                                       "offset": float(d.mean()), "shape_rms": float(np.sqrt(np.mean((d - d.mean()) ** 2))),
                                       "total_rms": float(np.sqrt(np.mean(d ** 2)))})
    met = pd.DataFrame(rows)
    met.to_csv(OUT / "cycle_metrics_p3_vs_new.csv", index=False)
    pd.DataFrame([{"participant": p, "branch": br, "coordinate": c, "phase_pct": i, "mean_deg": v}
                  for (p, br, c), L in wfc.items() for i, v in enumerate(np.mean(L, axis=0))]).to_csv(OUT / "waveforms.csv", index=False)
    stp = pd.DataFrame(curves)
    stp.to_csv(OUT / "step_differences_cycles.csv", index=False)
    stp["joint"] = stp.coordinate.str.replace("_[lr]$", "", regex=True)
    ss = stp.groupby(["step", "joint"]).agg(total_rms=("total_rms", "median"), abs_offset=("offset", lambda x: float(np.median(np.abs(x)))),
                                             shape_rms=("shape_rms", "median")).reset_index()
    ss.to_csv(OUT / "step_differences_summary.csv", index=False)
    met["joint"] = met.coordinate.str.replace("_[lr]$", "", regex=True)
    z = met.assign(z=np.arctanh(np.clip(met.r, -0.999999, 0.999999)))
    tl = z.groupby(["participant", "trial", "branch", "coordinate"]).agg(z=("z", "mean"), rmse=("rmse", "mean"), rom=("rom", "mean")).reset_index()
    pl = tl.groupby(["participant", "branch", "coordinate"]).agg(z=("z", "mean"), rmse=("rmse", "mean"), rom=("rom", "mean")).reset_index()
    br = pl.groupby(["participant", "branch"]).agg(z=("z", "mean"), rmse=("rmse", "mean"), rom=("rom", "mean")).reset_index()  # = final-report aggregation
    br["r"] = np.tanh(br.z)
    br.to_csv(OUT / "branch_summary.csv", index=False)
    rom = met.groupby(["participant", "joint", "branch"]).rom.mean().unstack().round(1)
    rom.to_csv(OUT / "rom_by_branch.csv")
    mount = mounting_differences()
    return {"cycles": int(met.groupby(["bout_id", "side", "stride", "coordinate"]).ngroups), **mount}


def mounting_differences() -> dict:
    """AMP (original P3) vs Klein (new) mounting, per sensor: total angle, flexion-axis (body Z) and long-axis
    (body Y) disagreement, and whether the AMP permutation is a loss-preserving (Klein) element."""

    rows = []
    orig = read_json(ORIG_RESULTS / "rss_matrices.json")["sessions"]
    for sess in sorted(eval_bouts().session_id.unique()):
        M = mountings(sess)
        amp = dict(M.get("AMP", {}))
        for sid, rec in orig.get(sess, {}).items():      # the original P3 C_hat (incl. pelvis, nominal-geometry rule)
            if "ssa" in rec and "C_hat_primary" in rec["ssa"]:
                amp[sid] = np.asarray(rec["ssa"]["C_hat_primary"])
        M["AMP"] = amp
        for sid in M.get("AMP", {}):
            if sid not in M.get("RSS_K", {}):
                continue
            Ca, Ck, Cn = M["AMP"][sid], M["RSS_K"][sid], M["NOM"][sid]
            rows.append({"session_id": sess, "sid": sid, "body": BY_SID[sid].body,
                         "amp_vs_klein_deg": float(rot.geodesic_deg(Ca, Ck)),
                         "amp_vs_nom_deg": float(rot.geodesic_deg(Ca, Cn)), "klein_vs_nom_deg": float(rot.geodesic_deg(Ck, Cn)),
                         "flexion_axis_diff_deg": float(np.degrees(np.arccos(np.clip(Ca[2] @ Ck[2], -1, 1)))),
                         "long_axis_diff_deg": float(np.degrees(np.arccos(np.clip(Ca[1] @ Ck[1], -1, 1))))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mounting_amp_vs_klein.csv", index=False)
    df["segment"] = df.body.str.replace("_[lr]$", "", regex=True)
    s = df.groupby("segment")[["amp_vs_klein_deg", "amp_vs_nom_deg", "klein_vs_nom_deg", "flexion_axis_diff_deg", "long_axis_diff_deg"]].median().round(1)
    s.to_csv(OUT / "mounting_amp_vs_klein_summary.csv")
    return {"mounting_rows": len(df)}
