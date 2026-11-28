"""Stage D: cycle-level metrics against the external optical template, aggregation and paired contrasts.

Refuses to run unless manifests/freeze_manifest.json exists and the current config / code / split / events /
RSS-matrix hashes equal the frozen ones (optical agreement is computed only after the freeze).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import opensense as os_
from .inventory import config
from .io_inhouse import FS
from .paths import CONFIGS, MANIFESTS, PROCESSED, RESULTS, code_hash, read_json, sha256_file, write_json
from .pipeline import BRANCHES, PRIMARY
from .reference import template

COORD_REQ = {"hip": ("pelvis", "femur"), "knee": ("femur", "tibia"), "ankle": ("tibia", "calcn")}
CONTRASTS = [("P3", "P2", "primary"), ("P2", "P1", "filtering"), ("P3", "P1", "total"),
             ("P3n", "P2", "secondary: nominal-only assignment"), ("P3h", "P2", "secondary: mount-consistent heading"),
             ("P4", "P1", "secondary: RSS without SSA"), ("P2g", "P1", "sensitivity: existing gyro-domain SSA"),
             ("P3g", "P2g", "sensitivity: RSS on existing gyro-domain SSA")]


def freeze_hashes() -> dict:
    return {"config_sha256": sha256_file(CONFIGS / "frozen_config.json"), "code_sha256": code_hash(),
            "split_manifest_sha256": sha256_file(MANIFESTS / "split_manifest.csv"),
            "gait_events_sha256": sha256_file(MANIFESTS / "gait_events.csv"),
            "sensor_inclusion_sha256": sha256_file(MANIFESTS / "sensor_inclusion.csv"),
            "rss_matrices_sha256": sha256_file(RESULTS / "rss_matrices.json"),
            "reference_template_sha256": sha256_file(MANIFESTS / "reference_template.csv")}


def check_freeze() -> dict:
    f = MANIFESTS / "freeze_manifest.json"
    if not f.exists():
        raise RuntimeError("no freeze manifest: run `freeze` before optical scoring")
    frozen = read_json(f)["hashes"]
    now = freeze_hashes()
    diff = {k: (frozen.get(k), v) for k, v in now.items() if frozen.get(k) != v}
    if diff:
        raise RuntimeError(f"frozen inputs changed since the freeze: {list(diff)}")
    return now


def _available(coord: str, side: str, bodies: set) -> bool:
    joint = coord.split("_")[0]
    a, b = COORD_REQ[joint]
    need = [a if a == "pelvis" else f"{a}_{side}", f"{b}_{side}"]
    return all(n in bodies for n in need)


def normalise(t_samples: np.ndarray, y: np.ndarray, a: int, b: int, n: int = 101) -> np.ndarray:
    tq = np.linspace(a, b, n)
    idx = np.arange(len(y))
    if a < 0 or b > len(y) - 1:
        return np.full(n, np.nan)
    return np.interp(tq, idx, y, left=np.nan, right=np.nan)


def cycle_metrics(y: np.ndarray, g: np.ndarray, flat_thr: float, rom_min: float) -> dict:
    ok = np.isfinite(y) & np.isfinite(g)
    if ok.sum() < len(y):
        return {"valid": False}
    yc, gc = y - y.mean(), g - g.mean()
    flat = bool(np.std(y, ddof=0) < flat_thr or np.std(g, ddof=0) < flat_thr)
    r = np.nan if flat else float(np.sum(yc * gc) / np.sqrt(np.sum(yc ** 2) * np.sum(gc ** 2)))
    rom_g = float(np.ptp(g))
    return {"valid": True, "flat": flat, "r": r, "rmse": float(np.sqrt(np.mean((y - g) ** 2))),
            "rmse_centered": float(np.sqrt(np.mean((yc - gc) ** 2))), "bias": float(y.mean() - g.mean()),
            "rom_imu": float(np.ptp(y)), "rom_ref": rom_g, "rom_ratio": float(np.ptp(y) / rom_g) if rom_g >= rom_min else np.nan,
            "sd_imu": float(np.std(y))}


def fisher(r, eps):
    return np.arctanh(np.clip(r, -1 + eps, 1 - eps))


def run(dry_run: bool = False) -> dict:
    """dry_run: exercise the scoring code against a SYNTHETIC sinusoidal template (no optical data touched,
    outputs go to results/dry_run/, no freeze required)."""

    global RESULTS
    hashes = {} if dry_run else check_freeze()
    out_root = RESULTS
    if dry_run:
        RESULTS = RESULTS / "dry_run"
        RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        return _run(hashes, dry_run)
    finally:
        RESULTS = out_root


def _run(hashes: dict, dry_run: bool) -> dict:
    cfg = config()
    ev_cfg = cfg["evaluation"]
    split = pd.read_csv(MANIFESTS / "split_manifest.csv")
    evdf = pd.read_csv(MANIFESTS / "gait_events.csv")
    ref = pd.read_csv(MANIFESTS / "reference_template.csv")
    if dry_run:
        ref = ref.copy()
        ref["mean_deg"] = 20 * np.sin(2 * np.pi * ref["phase_pct"] / 100.0)
        split = split[split.bout_id == "P01_2025-10-11_T02_ph02"]
    coords = [f"{c}_{s}" for s in ev_cfg["sides"] for c in ev_cfg["scored_coordinates"]]
    rows, curves = [], []
    coverage = []
    for _, b in split[split.role == "evaluation"].iterrows():
        sset = PROCESSED / b.session_id / b.bout_id / "ik_sensor_set.json"
        if not sset.exists():
            coverage.append({"bout_id": b.bout_id, "status": "no_ik_sensor_set"})
            continue
        sens = read_json(sset)["sensors"]
        from .register import BY_SID

        bodies = {BY_SID[s].body for s in sens}
        tabs = {}
        ik_root = (RESULTS.parent if dry_run else RESULTS) / "ik"
        for br in BRANCHES:
            mots = [p for p in sorted((ik_root / b.bout_id / br).glob("*.mot")) if "orientationErrors" not in p.name]
            if mots:
                tabs[br] = os_.read_mot(mots[-1])
        for side in ev_cfg["sides"]:
            st = evdf[(evdf.bout_id == b.bout_id) & (evdf.side == side)]
            acc = st[st.accepted]
            coverage.append({"bout_id": b.bout_id, "participant": b.participant, "session_id": b.session_id, "side": side,
                             "strides_detected": len(st), "strides_accepted": len(acc),
                             "strides_rejected": len(st) - len(acc),
                             "rejection_reasons": ";".join(sorted(set(";".join(st[~st.accepted].reasons.fillna("")).split(";")) - {""})),
                             "branches_with_ik": ",".join(sorted(tabs)), "ik_sensors": ";".join(sens)})
            for coord in [c for c in coords if c.endswith("_" + side)]:
                base = coord[:-2]
                g, _ = template(ref, coord)
                if not _available(base, side, bodies):
                    for _, cy in acc.iterrows():
                        for br in BRANCHES:
                            rows.append({"bout_id": b.bout_id, "participant": b.participant, "session_id": b.session_id,
                                         "trial": int(b.trial), "phase": b.phase, "side": side, "stride": int(cy.stride),
                                         "branch": br, "coordinate": coord, "valid": False, "unavailable": "sensor_missing"})
                    continue
                for br, tab in tabs.items():
                    y_all = os_.coordinate_deg(tab, coord)
                    # IK samples are at t = i / FS from 0
                    for _, cy in acc.iterrows():
                        y = normalise(None, y_all, int(cy.hs_start), int(cy.hs_end), ev_cfg["phase_points"])
                        m = cycle_metrics(y, g, ev_cfg["flat_sd_threshold_deg"], ev_cfg["rom_ratio_min_reference_rom_deg"])
                        m_s = np.std(y) if np.isfinite(y).all() else np.nan
                        rows.append({"bout_id": b.bout_id, "participant": b.participant, "session_id": b.session_id,
                                     "trial": int(b.trial), "phase": b.phase, "side": side, "stride": int(cy.stride),
                                     "branch": br, "coordinate": coord, "unavailable": "", **m,
                                     "flat_sensitivity": bool(np.isfinite(m_s) and m_s < ev_cfg["flat_sd_sensitivity_deg"])})
                        if m.get("valid"):
                            curves.append({"participant": b.participant, "bout_id": b.bout_id, "trial": int(b.trial),
                                           "branch": br, "coordinate": coord, "stride": int(cy.stride), "curve": y})
    cm = pd.DataFrame(rows)
    cm["valid"] = cm["valid"].fillna(False).astype(bool)
    # paired-complete flag: the cycle is valid in all primary branches
    key = ["bout_id", "side", "stride", "coordinate"]
    pv = cm[cm.branch.isin(PRIMARY)].groupby(key)["valid"].agg(lambda s: bool(s.all() and len(s) == len(PRIMARY)))
    cm = cm.merge(pv.rename("paired_complete_primary").reset_index(), on=key, how="left")
    allv = cm.groupby(key)["valid"].agg(lambda s: bool(s.all() and len(s) == len(BRANCHES)))
    cm = cm.merge(allv.rename("paired_complete_all").reset_index(), on=key, how="left")
    eps = ev_cfg["fisher_clip_eps"]
    cm["z"] = fisher(cm["r"], eps)
    cm.to_csv(RESULTS / "cycle_metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(RESULTS / "coverage.csv", index=False)
    # mean waveforms per participant / branch / coordinate (paired-complete-all cycles)
    wf = []
    cdf = pd.DataFrame(curves)
    pc = cm[cm.paired_complete_all][key].drop_duplicates()
    pc_set = set(map(tuple, pc[["bout_id", "side", "stride", "coordinate"]].values))
    for (p, br, coord), grp in cdf.groupby(["participant", "branch", "coordinate"]):
        sel = [row.curve for row in grp.itertuples() if (row.bout_id, coord[-1], row.stride, coord) in pc_set]
        if not sel:
            continue
        C = np.vstack(sel)
        # trial means first, then mean of trial means (equal trial weight)
        tr = [np.vstack([row.curve for row in g2.itertuples() if (row.bout_id, coord[-1], row.stride, coord) in pc_set]).mean(axis=0)
              for _, g2 in grp.groupby("trial") if any((row.bout_id, coord[-1], row.stride, coord) in pc_set for row in g2.itertuples())]
        M = np.vstack(tr).mean(axis=0)
        for i in range(C.shape[1]):
            wf.append({"participant": p, "branch": br, "coordinate": coord, "phase_pct": i, "mean_deg": M[i],
                       "sd_cycles_deg": C[:, i].std(ddof=1) if len(C) > 1 else np.nan, "n_cycles": len(C), "n_trials": len(tr)})
    pd.DataFrame(wf).to_csv(RESULTS / "waveforms.csv", index=False)
    pm, ps = aggregate(cm, cfg)
    write_json(RESULTS / "evaluation_hashes.json", hashes)
    return {"cycles": int(cm[cm.valid].shape[0]), "participant_rows": len(pm), "paired_rows": len(ps)}


def _trial_level(cm: pd.DataFrame, subset: str) -> pd.DataFrame:
    d = cm[cm.valid & cm[subset]].copy()
    agg = d.groupby(["participant", "trial", "branch", "coordinate"]).agg(
        z=("z", "mean"), n_r=("z", lambda s: int(s.notna().sum())), rmse=("rmse", "mean"),
        rmse_centered=("rmse_centered", "mean"), bias=("bias", "mean"), rom_ratio=("rom_ratio", "mean"),
        n_cycles=("valid", "size"), n_flat=("flat", "sum")).reset_index()
    return agg


def aggregate(cm: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = cfg["evaluation"]
    out_p, out_c = [], []
    for subset in ("paired_complete_primary", "paired_complete_all"):
        tl = _trial_level(cm, subset)
        branches = PRIMARY if subset == "paired_complete_primary" else list(BRANCHES)
        tl = tl[tl.branch.isin(branches)]
        pl = tl.groupby(["participant", "branch", "coordinate"]).agg(
            z=("z", "mean"), rmse=("rmse", "mean"), rmse_centered=("rmse_centered", "mean"), bias=("bias", "mean"),
            rom_ratio=("rom_ratio", "mean"), n_trials=("trial", "nunique"), n_cycles=("n_cycles", "sum"),
            n_flat=("n_flat", "sum")).reset_index()
        pl["r"] = np.tanh(pl["z"])
        pl["analysis_set"] = subset
        out_p.append(pl)
        rng = np.random.default_rng(int(ev["bootstrap_seed"]))
        for hi, lo, label in CONTRASTS:
            if hi not in branches or lo not in branches:
                continue
            a = pl[pl.branch == hi].set_index(["participant", "coordinate"])
            b = pl[pl.branch == lo].set_index(["participant", "coordinate"])
            j = a.join(b, lsuffix="_hi", rsuffix="_lo", how="inner")
            for (p, coord), r in j.iterrows():
                # within-participant trial-cluster bootstrap of delta z (descriptive)
                ta = tl[(tl.participant == p) & (tl.coordinate == coord) & (tl.branch == hi)].set_index("trial")["z"]
                tb = tl[(tl.participant == p) & (tl.coordinate == coord) & (tl.branch == lo)].set_index("trial")["z"]
                dz_tr = (ta - tb).dropna().to_numpy()
                lo_ci = hi_ci = np.nan
                if len(dz_tr) >= 2:
                    bs = [np.mean(rng.choice(dz_tr, len(dz_tr), replace=True)) for _ in range(int(ev["bootstrap_resamples"]))]
                    lo_ci, hi_ci = np.percentile(bs, [2.5, 97.5])
                out_c.append({"analysis_set": subset, "contrast": f"{hi}-{lo}", "label": label, "participant": p,
                              "coordinate": coord, "delta_z": r.z_hi - r.z_lo, "delta_r": np.tanh(r.z_hi) - np.tanh(r.z_lo),
                              "r_hi": np.tanh(r.z_hi), "r_lo": np.tanh(r.z_lo),
                              "delta_rmse": r.rmse_hi - r.rmse_lo, "delta_rmse_centered": r.rmse_centered_hi - r.rmse_centered_lo,
                              "delta_bias": r.bias_hi - r.bias_lo, "delta_rom_ratio": r.rom_ratio_hi - r.rom_ratio_lo,
                              "n_trials": int(min(r.n_trials_hi, r.n_trials_lo)), "trial_boot_ci_delta_z_lo": lo_ci,
                              "trial_boot_ci_delta_z_hi": hi_ci})
            # primary aggregate per participant: mean z over coordinate-sides available in both branches
            for p in sorted(set(j.index.get_level_values(0))):
                jp = j.loc[p].dropna(subset=["z_hi", "z_lo"])
                if jp.empty:
                    continue
                zh, zl = jp.z_hi.mean(), jp.z_lo.mean()
                out_c.append({"analysis_set": subset, "contrast": f"{hi}-{lo}", "label": label, "participant": p,
                              "coordinate": "AGGREGATE", "delta_z": zh - zl, "delta_r": np.tanh(zh) - np.tanh(zl),
                              "r_hi": np.tanh(zh), "r_lo": np.tanh(zl), "n_coordinates": len(jp),
                              "coordinates_included": ";".join(jp.index),
                              "delta_rmse": jp.rmse_hi.mean() - jp.rmse_lo.mean(),
                              "delta_rmse_centered": jp.rmse_centered_hi.mean() - jp.rmse_centered_lo.mean()})
    pm = pd.concat(out_p)
    pc = pd.DataFrame(out_c)
    # group level: equal participant weight; participant-cluster bootstrap (2 clusters -> flagged as uninformative)
    rng = np.random.default_rng(int(ev["bootstrap_seed"]))
    grp = []
    for (subset, con, coord), g in pc.groupby(["analysis_set", "contrast", "coordinate"]):
        dz = g.delta_z.dropna().to_numpy()
        if not len(dz):
            continue
        bs = [np.mean(rng.choice(dz, len(dz), replace=True)) for _ in range(int(ev["bootstrap_resamples"]))]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        grp.append({"analysis_set": subset, "contrast": con, "label": g.label.iloc[0], "participant": "GROUP",
                    "coordinate": coord, "delta_z": dz.mean(), "delta_r": np.nan if coord == "AGGREGATE" else g.delta_r.mean(),
                    "n_participants": len(dz), "cluster_boot_ci_delta_z_lo": lo, "cluster_boot_ci_delta_z_hi": hi,
                    "ci_note": "participant-cluster bootstrap with n=%d participants: not an inferential interval" % len(dz),
                    "delta_rmse": g.delta_rmse.mean(), "delta_rmse_centered": g.delta_rmse_centered.mean()})
    pc = pd.concat([pc, pd.DataFrame(grp)], ignore_index=True)
    pm.to_csv(RESULTS / "participant_metrics.csv", index=False)
    pc.to_csv(RESULTS / "paired_summary.csv", index=False)
    return pm, pc


def ik_residuals() -> pd.DataFrame:
    rows = []
    for d in sorted((RESULTS / "ik").glob("*/*")):
        errs = sorted(d.glob("*orientationErrors*.sto"))
        if not errs:
            continue
        t = os_.read_mot(errs[-1])
        for lab, v in t["columns"].items():
            v = np.asarray(v, float)
            vd = v if t["in_degrees"] else np.degrees(v)
            rows.append({"bout_id": d.parent.name, "branch": d.name, "imu": lab, "median_deg": float(np.nanmedian(vd)),
                         "p95_deg": float(np.nanpercentile(vd, 95)), "max_deg": float(np.nanmax(vd))})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "ik_orientation_residuals.csv", index=False)
    return df
