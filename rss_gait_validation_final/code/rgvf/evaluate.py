"""Template scoring for the four conditions.  Definitions identical to the original rgv.evaluate and the revision:
same WBDS reference template, gait events, cycle normalisation (101 points), cycle metrics, Fisher-z aggregation
cycle -> trial -> participant, trial bootstrap.  Primary analysis set = cycle-coordinates valid in ALL four
conditions.  Refuses to run unless the freeze manifest (written before scoring) matches."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .conditions import eval_bouts, mot_path
from .paths import (CONFIGS, MANIFESTS, ORIG_MANIFESTS, PROCESSED, RESULTS, REV_DIAG, activate, code_hash, config,
                    orig_config, read_json, sha256_file, write_json)

activate()
from rgv import opensense as os_  # noqa: E402
from rgv.evaluate import _available, cycle_metrics, fisher, normalise  # noqa: E402
from rgv.reference import template  # noqa: E402
from rgv.register import BY_SID  # noqa: E402


# ------------------------------------------------------------------------------------------------- freeze
def _mot_hashes() -> str:
    import hashlib

    h = hashlib.sha256()
    for _, b in eval_bouts().iterrows():
        for c in config()["order"]:
            p = mot_path(b.bout_id, c)
            h.update(f"{b.bout_id}/{c}:".encode())
            h.update(sha256_file(p).encode() if p else b"missing")
    return h.hexdigest()


def freeze_hashes() -> dict:
    return {"final_config_sha256": sha256_file(CONFIGS / "final_config.json"), "final_code_sha256": code_hash(),
            "joint_angle_outputs_sha256": _mot_hashes(),
            "rss_k_source_sha256": sha256_file(REV_DIAG / "restart_reanalysis.csv"),
            "joint_tables_sha256": sha256_file(PROCESSED / "joint_tables.npz"),
            "original_split_sha256": sha256_file(ORIG_MANIFESTS / "split_manifest.csv"),
            "original_events_sha256": sha256_file(ORIG_MANIFESTS / "gait_events.csv"),
            "reference_template_sha256": sha256_file(ORIG_MANIFESTS / "reference_template.csv")}


def freeze(note: str = "") -> dict:
    f = MANIFESTS / "final_freeze_manifest.json"
    if f.exists() and not note:
        raise SystemExit("re-freezing requires --note")
    if f.exists():
        hist = MANIFESTS / "freeze_history"
        hist.mkdir(exist_ok=True)
        old = read_json(f)
        write_json(hist / f"final_freeze_{old['time'].replace(':', '')}.json", old)
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note or "freeze of all four conditions before template scoring",
           "hashes": freeze_hashes()}
    write_json(f, out)
    return out


def check_freeze() -> dict:
    f = MANIFESTS / "final_freeze_manifest.json"
    if not f.exists():
        raise RuntimeError("no freeze manifest: run `freeze` before template scoring")
    frozen, now = read_json(f)["hashes"], freeze_hashes()
    diff = [k for k in now if frozen.get(k) != now[k]]
    if diff:
        raise RuntimeError(f"frozen inputs changed since the freeze: {diff}")
    return now


# ------------------------------------------------------------------------------------------------- scoring
def run() -> dict:
    hashes = check_freeze()
    cfg, ev = config(), orig_config()["evaluation"]
    CONDS = cfg["order"]
    evdf = pd.read_csv(ORIG_MANIFESTS / "gait_events.csv")
    ref = pd.read_csv(ORIG_MANIFESTS / "reference_template.csv")
    coords = [f"{c}_{s}" for s in ev["sides"] for c in ev["scored_coordinates"]]
    rows, curves = [], []
    for _, b in eval_bouts().iterrows():
        sens = read_json(PROCESSED / b.session_id / b.bout_id / "ik_sensor_set.json")["sensors"]
        bodies = {BY_SID[s].body for s in sens}
        tabs = {c: os_.read_mot(p) for c in CONDS if (p := mot_path(b.bout_id, c)) is not None}
        for side in ev["sides"]:
            acc = evdf[(evdf.bout_id == b.bout_id) & (evdf.side == side) & evdf.accepted]
            for coord in [c for c in coords if c.endswith("_" + side)]:
                g, _ = template(ref, coord)
                avail = _available(coord[:-2], side, bodies)
                for cond in CONDS:
                    tab = tabs.get(cond)
                    y_all = os_.coordinate_deg(tab, coord) if (tab is not None and avail) else None
                    for _, cy in acc.iterrows():
                        base = {"bout_id": b.bout_id, "participant": b.participant, "session_id": b.session_id,
                                "trial": int(b.trial), "phase": b.phase, "side": side, "stride": int(cy.stride),
                                "condition": cond, "coordinate": coord}
                        if y_all is None:
                            rows.append({**base, "valid": False, "unavailable": "sensor_missing" if not avail else "no_output"})
                            continue
                        y = normalise(None, y_all, int(cy.hs_start), int(cy.hs_end), ev["phase_points"])
                        m = cycle_metrics(y, g, ev["flat_sd_threshold_deg"], ev["rom_ratio_min_reference_rom_deg"])
                        rows.append({**base, "unavailable": "", **m})
                        if m.get("valid"):
                            curves.append({**base, "curve": y})
    cm = pd.DataFrame(rows)
    cm["valid"] = cm["valid"].fillna(False).astype(bool)
    key = ["bout_id", "side", "stride", "coordinate"]
    allv = cm.groupby(key)["valid"].agg(lambda s: bool(s.all() and len(s) == len(CONDS)))
    cm = cm.merge(allv.rename("paired_complete_all").reset_index(), on=key, how="left")
    cm["z"] = fisher(cm["r"], ev["fisher_clip_eps"])
    cm.to_csv(RESULTS / "cycle_metrics.csv", index=False)
    # waveforms on identical cycles (equal trial weight)
    cdf = pd.DataFrame(curves)
    keep = set(map(tuple, cm[cm.paired_complete_all][key].drop_duplicates().values))
    wf = []
    for (p, cond, coord), grp in cdf.groupby(["participant", "condition", "coordinate"]):
        sel = grp[[(r.bout_id, r.side, r.stride, r.coordinate) in keep for r in grp.itertuples()]]
        if sel.empty:
            continue
        C = np.vstack(sel.curve.values)
        M = np.vstack([np.vstack(g2.curve.values).mean(axis=0) for _, g2 in sel.groupby("trial")]).mean(axis=0)
        for i in range(C.shape[1]):
            wf.append({"participant": p, "condition": cond, "coordinate": coord, "phase_pct": i, "mean_deg": M[i],
                       "sd_cycles_deg": C[:, i].std(ddof=1) if len(C) > 1 else np.nan, "n_cycles": len(C)})
    pd.DataFrame(wf).to_csv(RESULTS / "waveforms.csv", index=False)
    pm, pc = aggregate(cm, ev, cfg)
    # validity accounting per condition (all cycles, before pairing)
    va = cm.groupby(["participant", "condition", "coordinate"]).agg(n=("valid", "size"), n_valid=("valid", "sum")).reset_index()
    va.to_csv(RESULTS / "validity_by_condition.csv", index=False)
    write_json(RESULTS / "evaluation_hashes.json", hashes)
    return {"cycle_coordinates_valid_all_conditions": int(cm[cm.paired_complete_all].groupby(key).ngroups),
            "participant_rows": len(pm), "contrast_rows": len(pc)}


def aggregate(cm: pd.DataFrame, ev: dict, cfg: dict):
    d = cm[cm.valid & cm.paired_complete_all]
    tl = d.groupby(["participant", "trial", "condition", "coordinate"]).agg(
        z=("z", "mean"), rmse=("rmse", "mean"), rmse_centered=("rmse_centered", "mean"), bias=("bias", "mean"),
        rom_ratio=("rom_ratio", "mean"), n_cycles=("valid", "size")).reset_index()
    pl = tl.groupby(["participant", "condition", "coordinate"]).agg(
        z=("z", "mean"), rmse=("rmse", "mean"), rmse_centered=("rmse_centered", "mean"), bias=("bias", "mean"),
        rom_ratio=("rom_ratio", "mean"), n_trials=("trial", "nunique"), n_cycles=("n_cycles", "sum")).reset_index()
    pl["r"] = np.tanh(pl["z"])
    pl.to_csv(RESULTS / "participant_metrics.csv", index=False)
    out = []
    rng = np.random.default_rng(int(ev["bootstrap_seed"]))
    for hi, lo, label in cfg["contrasts"]:
        a = pl[pl.condition == hi].set_index(["participant", "coordinate"])
        b = pl[pl.condition == lo].set_index(["participant", "coordinate"])
        j = a.join(b, lsuffix="_hi", rsuffix="_lo", how="inner")
        for (p, coord), r in j.iterrows():
            ta = tl[(tl.participant == p) & (tl.coordinate == coord) & (tl.condition == hi)].set_index("trial")["z"]
            tb = tl[(tl.participant == p) & (tl.coordinate == coord) & (tl.condition == lo)].set_index("trial")["z"]
            dz = (ta - tb).dropna().to_numpy()
            lo_ci = hi_ci = np.nan
            if len(dz) >= 2:
                bs = [np.mean(rng.choice(dz, len(dz))) for _ in range(int(ev["bootstrap_resamples"]))]
                lo_ci, hi_ci = np.percentile(bs, [2.5, 97.5])
            out.append({"contrast": f"{hi}-{lo}", "label": label, "participant": p, "coordinate": coord,
                        "r_hi": np.tanh(r.z_hi), "r_lo": np.tanh(r.z_lo), "delta_r": np.tanh(r.z_hi) - np.tanh(r.z_lo),
                        "delta_z": r.z_hi - r.z_lo, "delta_rmse": r.rmse_hi - r.rmse_lo,
                        "delta_rmse_centered": r.rmse_centered_hi - r.rmse_centered_lo, "delta_bias": r.bias_hi - r.bias_lo,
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
    # per-condition aggregate (participant level)
    agg = pl.groupby(["participant", "condition"]).agg(z=("z", "mean"), rmse=("rmse", "mean"),
                                                      rmse_centered=("rmse_centered", "mean"),
                                                      abs_bias=("bias", lambda s: np.mean(np.abs(s))),
                                                      rom_ratio=("rom_ratio", "mean"), n_coordinates=("coordinate", "size")).reset_index()
    agg["r"] = np.tanh(agg["z"])
    agg.to_csv(RESULTS / "condition_aggregate.csv", index=False)
    return pl, pc
