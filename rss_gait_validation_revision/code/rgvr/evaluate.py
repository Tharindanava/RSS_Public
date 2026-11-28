"""Template scoring of the revision (definitions identical to the original rgv.evaluate: same reference template,
same cycle normalisation, metrics, Fisher-z aggregation cycle -> trial -> participant).  Differences:
  * branch set = reused original P2, P3, P3h, P3n + the revised branches of configs/revision_config.json
  * primary analysis set = cycles valid in EVERY branch (identical valid samples for all contrasts)
  * refuses to run unless the revision freeze manifest matches.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import ORIG_MANIFESTS, PROCESSED, RESULTS, activate, config, orig_config, read_json, write_json
from .revised import BRANCHES, check_freeze, mot_path

activate()
from rgv import opensense as os_  # noqa: E402
from rgv.evaluate import _available, cycle_metrics, fisher, normalise  # noqa: E402
from rgv.reference import template  # noqa: E402
from rgv.register import BY_SID  # noqa: E402


def run() -> dict:
    hashes = check_freeze()
    rcfg, ocfg = config(), orig_config()
    ev = ocfg["evaluation"]
    split = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    evdf = pd.read_csv(ORIG_MANIFESTS / "gait_events.csv")
    ref = pd.read_csv(ORIG_MANIFESTS / "reference_template.csv")
    coords = [f"{c}_{s}" for s in ev["sides"] for c in ev["scored_coordinates"]]
    rows, curves = [], []
    for _, b in split[split.role == "evaluation"].iterrows():
        sset = PROCESSED / b.session_id / b.bout_id / "ik_sensor_set.json"
        sens = read_json(sset)["sensors"]
        bodies = {BY_SID[s].body for s in sens}
        tabs = {br: os_.read_mot(p) for br in BRANCHES if (p := mot_path(b.bout_id, br)) is not None}
        for side in ev["sides"]:
            acc = evdf[(evdf.bout_id == b.bout_id) & (evdf.side == side) & evdf.accepted]
            for coord in [c for c in coords if c.endswith("_" + side)]:
                g, _ = template(ref, coord)
                avail = _available(coord[:-2], side, bodies)
                for br in BRANCHES:
                    tab = tabs.get(br)
                    y_all = os_.coordinate_deg(tab, coord) if (tab is not None and avail) else None
                    for _, cy in acc.iterrows():
                        base = {"bout_id": b.bout_id, "participant": b.participant, "session_id": b.session_id,
                                "trial": int(b.trial), "phase": b.phase, "side": side, "stride": int(cy.stride),
                                "branch": br, "coordinate": coord}
                        if y_all is None:
                            rows.append({**base, "valid": False, "unavailable": "sensor_missing" if not avail else "no_ik"})
                            continue
                        y = normalise(None, y_all, int(cy.hs_start), int(cy.hs_end), ev["phase_points"])
                        m = cycle_metrics(y, g, ev["flat_sd_threshold_deg"], ev["rom_ratio_min_reference_rom_deg"])
                        rows.append({**base, "unavailable": "", **m})
                        if m.get("valid"):
                            curves.append({**base, "curve": y})
    cm = pd.DataFrame(rows)
    cm["valid"] = cm["valid"].fillna(False).astype(bool)
    key = ["bout_id", "side", "stride", "coordinate"]
    allv = cm.groupby(key)["valid"].agg(lambda s: bool(s.all() and len(s) == len(BRANCHES)))
    cm = cm.merge(allv.rename("paired_complete_all").reset_index(), on=key, how="left")
    cm["z"] = fisher(cm["r"], ev["fisher_clip_eps"])
    cm.to_csv(RESULTS / "cycle_metrics.csv", index=False)
    # waveforms (identical cycles; equal trial weight)
    cdf = pd.DataFrame(curves)
    keep = set(map(tuple, cm[cm.paired_complete_all][key].drop_duplicates().values))
    wf = []
    for (p, br, coord), grp in cdf.groupby(["participant", "branch", "coordinate"]):
        sel = grp[[(r.bout_id, r.side, r.stride, r.coordinate) in keep for r in grp.itertuples()]]
        if sel.empty:
            continue
        C = np.vstack(sel.curve.values)
        tr = [np.vstack(g2.curve.values).mean(axis=0) for _, g2 in sel.groupby("trial")]
        M = np.vstack(tr).mean(axis=0)
        for i in range(C.shape[1]):
            wf.append({"participant": p, "branch": br, "coordinate": coord, "phase_pct": i, "mean_deg": M[i],
                       "sd_cycles_deg": C[:, i].std(ddof=1) if len(C) > 1 else np.nan, "n_cycles": len(C)})
    pd.DataFrame(wf).to_csv(RESULTS / "waveforms.csv", index=False)
    pm, pc = aggregate(cm, ev, rcfg)
    write_json(RESULTS / "evaluation_hashes.json", hashes)
    return {"cycles_valid_all_branches": int(cm[cm.paired_complete_all].groupby(key).ngroups),
            "participant_rows": len(pm), "contrast_rows": len(pc)}


def aggregate(cm: pd.DataFrame, ev: dict, rcfg: dict):
    d = cm[cm.valid & cm.paired_complete_all]
    tl = d.groupby(["participant", "trial", "branch", "coordinate"]).agg(
        z=("z", "mean"), rmse=("rmse", "mean"), rmse_centered=("rmse_centered", "mean"), bias=("bias", "mean"),
        rom_ratio=("rom_ratio", "mean"), n_cycles=("valid", "size"), n_flat=("flat", "sum")).reset_index()
    pl = tl.groupby(["participant", "branch", "coordinate"]).agg(
        z=("z", "mean"), rmse=("rmse", "mean"), rmse_centered=("rmse_centered", "mean"), bias=("bias", "mean"),
        rom_ratio=("rom_ratio", "mean"), n_trials=("trial", "nunique"), n_cycles=("n_cycles", "sum"),
        n_flat=("n_flat", "sum")).reset_index()
    pl["r"] = np.tanh(pl["z"])
    pl.to_csv(RESULTS / "participant_metrics.csv", index=False)
    out = []
    rng = np.random.default_rng(int(ev["bootstrap_seed"]))
    for hi, lo, label in rcfg["contrasts"]:
        a = pl[pl.branch == hi].set_index(["participant", "coordinate"])
        b = pl[pl.branch == lo].set_index(["participant", "coordinate"])
        j = a.join(b, lsuffix="_hi", rsuffix="_lo", how="inner")
        for (p, coord), r in j.iterrows():
            ta = tl[(tl.participant == p) & (tl.coordinate == coord) & (tl.branch == hi)].set_index("trial")["z"]
            tb = tl[(tl.participant == p) & (tl.coordinate == coord) & (tl.branch == lo)].set_index("trial")["z"]
            dz = (ta - tb).dropna().to_numpy()
            lo_ci = hi_ci = np.nan
            if len(dz) >= 2:
                bs = [np.mean(rng.choice(dz, len(dz))) for _ in range(int(ev["bootstrap_resamples"]))]
                lo_ci, hi_ci = np.percentile(bs, [2.5, 97.5])
            out.append({"contrast": f"{hi}-{lo}", "label": label, "participant": p, "coordinate": coord,
                        "r_hi": np.tanh(r.z_hi), "r_lo": np.tanh(r.z_lo), "delta_r": np.tanh(r.z_hi) - np.tanh(r.z_lo),
                        "delta_z": r.z_hi - r.z_lo, "delta_rmse": r.rmse_hi - r.rmse_lo,
                        "delta_rmse_centered": r.rmse_centered_hi - r.rmse_centered_lo,
                        "delta_bias": r.bias_hi - r.bias_lo, "delta_rom_ratio": r.rom_ratio_hi - r.rom_ratio_lo,
                        "n_cycles": int(r.n_cycles_hi), "trial_boot_ci_dz_lo": lo_ci, "trial_boot_ci_dz_hi": hi_ci})
        for p in sorted(set(j.index.get_level_values(0))):
            jp = j.loc[p]
            out.append({"contrast": f"{hi}-{lo}", "label": label, "participant": p, "coordinate": "AGGREGATE",
                        "r_hi": np.tanh(jp.z_hi.mean()), "r_lo": np.tanh(jp.z_lo.mean()),
                        "delta_r": np.tanh(jp.z_hi.mean()) - np.tanh(jp.z_lo.mean()), "delta_z": jp.z_hi.mean() - jp.z_lo.mean(),
                        "delta_rmse": jp.rmse_hi.mean() - jp.rmse_lo.mean(),
                        "delta_rmse_centered": jp.rmse_centered_hi.mean() - jp.rmse_centered_lo.mean(),
                        "n_coordinates": len(jp)})
    pc = pd.DataFrame(out)
    pc.to_csv(RESULTS / "paired_summary.csv", index=False)
    return pl, pc
