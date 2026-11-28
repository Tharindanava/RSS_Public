"""Template scoring.  Definitions identical to rgv.evaluate / rgvf.evaluate: WBDS template, original gait events,
101-point cycle normalisation, cycle metrics, Fisher-z aggregation cycle -> trial -> participant, trial bootstrap.
Primary analysis set = cycle-coordinates valid in ALL four conditions, on the evaluation bouts that have a processed
RSS file.  Also: the direct method's cross-fit check and the coordinate-range contact table."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import modes as M
from .conditions import eval_bouts, mot_path, orig_bodies
from .paths import (CONFIGS, MANIFESTS, NEWDATA, ORIG_MANIFESTS, PROCESSED, RESULTS, activate, code_hash, config,
                    orig_config, read_json, sha256_file, write_json)

activate()
from rgv import opensense as os_  # noqa: E402
from rgv.evaluate import _available, cycle_metrics, fisher, normalise  # noqa: E402
from rgv.reference import template  # noqa: E402

SENS = "IK_SSA_RSS_OFFSET"
SENS_ALL = ["IK_SSA_RSS_OFFSET", "IK_SSA_RSS_CALSIGN", "DIRECT_SSA_RSS_CALSIGN"]


# ------------------------------------------------------------------------------------------------- freeze
def _mot_hashes() -> str:
    import hashlib

    h = hashlib.sha256()
    for _, b in eval_bouts().iterrows():
        for c in config()["order"] + SENS_ALL:
            p = mot_path(b.bout_id, c)
            h.update(f"{b.bout_id}/{c}:".encode())
            h.update(sha256_file(p).encode() if p else b"missing")
    return h.hexdigest()


def freeze_hashes() -> dict:
    return {"config_sha256": sha256_file(CONFIGS / "config.json"), "code_sha256": code_hash(),
            "joint_angle_outputs_sha256": _mot_hashes(),
            "rss_manifest_sha256": sha256_file(NEWDATA / "manifest.csv"),
            "signs_sha256": sha256_file(PROCESSED / "signs.csv"), "offsets_sha256": sha256_file(PROCESSED / "offsets.csv"),
            "original_split_sha256": sha256_file(ORIG_MANIFESTS / "split_manifest.csv"),
            "original_events_sha256": sha256_file(ORIG_MANIFESTS / "gait_events.csv"),
            "reference_template_sha256": sha256_file(ORIG_MANIFESTS / "reference_template.csv")}


def freeze(note: str = "") -> dict:
    f = MANIFESTS / "freeze_manifest.json"
    if f.exists() and not note:
        raise SystemExit("re-freezing requires --note")
    if f.exists():
        hist = MANIFESTS / "freeze_history"
        hist.mkdir(exist_ok=True)
        old = read_json(f)
        write_json(hist / f"freeze_{old['time'].replace(':', '')}.json", old)
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "note": note or "freeze of all joint-angle outputs before the cycle-level scoring (signs/offsets already used the template by design)",
           "hashes": freeze_hashes()}
    write_json(f, out)
    return out


def check_freeze() -> dict:
    f = MANIFESTS / "freeze_manifest.json"
    if not f.exists():
        raise RuntimeError("no freeze manifest: run `freeze` before scoring")
    frozen, now = read_json(f)["hashes"], freeze_hashes()
    diff = [k for k in now if frozen.get(k) != now[k]]
    if diff:
        raise RuntimeError(f"frozen inputs changed since the freeze: {diff}")
    return now


# ------------------------------------------------------------------------------------------------- scoring
def _bodies(b, cond) -> set:
    if "reuse_original_branch" in config()["conditions"].get(cond, {}):
        return orig_bodies(b)
    ang, _ = M.load_segment_angles(b.bout_id)
    return set(ang)


def score(conds: list[str], tag: str = "") -> pd.DataFrame:
    ev = orig_config()["evaluation"]
    evdf = pd.read_csv(ORIG_MANIFESTS / "gait_events.csv")
    ref = pd.read_csv(ORIG_MANIFESTS / "reference_template.csv")
    coords = [f"{c}_{s}" for s in ev["sides"] for c in ev["scored_coordinates"]]
    rows, curves = [], []
    for _, b in eval_bouts().iterrows():
        tabs = {c: os_.read_mot(p) for c in conds if (p := mot_path(b.bout_id, c)) is not None}
        bod = {c: _bodies(b, c) for c in conds}
        for side in ev["sides"]:
            acc = evdf[(evdf.bout_id == b.bout_id) & (evdf.side == side) & evdf.accepted]
            for coord in [c for c in coords if c.endswith("_" + side)]:
                g, _ = template(ref, coord)
                for cond in conds:
                    tab = tabs.get(cond)
                    avail = _available(coord[:-2], side, bod[cond])
                    y_all = os_.coordinate_deg(tab, coord) if (tab is not None and avail and coord in tab["columns"]) else None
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
    allv = cm.groupby(key)["valid"].agg(lambda s: bool(s.all() and len(s) == len(conds)))
    cm = cm.merge(allv.rename("paired_complete_all").reset_index(), on=key, how="left")
    cm["z"] = fisher(cm["r"], ev["fisher_clip_eps"])
    cm.attrs["curves"] = curves
    return cm


def run() -> dict:
    hashes = check_freeze()
    cfg, ev = config(), orig_config()["evaluation"]
    CONDS = cfg["order"]
    cm = score(CONDS)
    curves = cm.attrs.pop("curves")
    cm.to_csv(RESULTS / "cycle_metrics.csv", index=False)
    key = ["bout_id", "side", "stride", "coordinate"]
    cdf = pd.DataFrame(curves)
    keep = set(map(tuple, cm[cm.paired_complete_all][key].drop_duplicates().values))
    wf = []
    for (p, cond, coord), grp in cdf.groupby(["participant", "condition", "coordinate"]):
        sel = grp[[(r.bout_id, r.side, r.stride, r.coordinate) in keep for r in grp.itertuples()]]
        if sel.empty:
            continue
        C = np.vstack(sel.curve.values)
        Mn = np.vstack([np.vstack(g2.curve.values).mean(axis=0) for _, g2 in sel.groupby("trial")]).mean(axis=0)
        for i in range(C.shape[1]):
            wf.append({"participant": p, "condition": cond, "coordinate": coord, "phase_pct": i, "mean_deg": Mn[i],
                       "sd_cycles_deg": C[:, i].std(ddof=1) if len(C) > 1 else np.nan, "n_cycles": len(C)})
    pd.DataFrame(wf).to_csv(RESULTS / "waveforms.csv", index=False)
    pm, pc = aggregate(cm, ev, cfg)
    va = cm.groupby(["participant", "condition", "coordinate"]).agg(n=("valid", "size"), n_valid=("valid", "sum")).reset_index()
    va.to_csv(RESULTS / "validity_by_condition.csv", index=False)
    sens = sensitivity(ev)
    cf = crossfit(ev)
    write_json(RESULTS / "evaluation_hashes.json", hashes)
    return {"cycle_coordinates_valid_all_conditions": int(cm[cm.paired_complete_all].groupby(key).ngroups),
            "participant_rows": len(pm), "contrast_rows": len(pc), "sensitivity": sens, "crossfit": cf}


def _levels(d: pd.DataFrame):
    tl = d.groupby(["participant", "trial", "condition", "coordinate"]).agg(
        z=("z", "mean"), rmse=("rmse", "mean"), rmse_centered=("rmse_centered", "mean"), bias=("bias", "mean"),
        rom_ratio=("rom_ratio", "mean"), n_cycles=("valid", "size")).reset_index()
    pl = tl.groupby(["participant", "condition", "coordinate"]).agg(
        z=("z", "mean"), rmse=("rmse", "mean"), rmse_centered=("rmse_centered", "mean"), bias=("bias", "mean"),
        rom_ratio=("rom_ratio", "mean"), n_trials=("trial", "nunique"), n_cycles=("n_cycles", "sum")).reset_index()
    pl["r"] = np.tanh(pl["z"])
    return tl, pl


def _cond_agg(pl: pd.DataFrame) -> pd.DataFrame:
    agg = pl.groupby(["participant", "condition"]).agg(z=("z", "mean"), rmse=("rmse", "mean"),
                                                      rmse_centered=("rmse_centered", "mean"),
                                                      abs_bias=("bias", lambda s: np.mean(np.abs(s))),
                                                      rom_ratio=("rom_ratio", "mean"), n_coordinates=("coordinate", "size")).reset_index()
    agg["r"] = np.tanh(agg["z"])
    return agg


def aggregate(cm: pd.DataFrame, ev: dict, cfg: dict):
    d = cm[cm.valid & cm.paired_complete_all]
    tl, pl = _levels(d)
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
    _cond_agg(pl).to_csv(RESULTS / "condition_aggregate.csv", index=False)
    return pl, pc


# ------------------------------------------------------------------------------------------------- sensitivity
def sensitivity(ev: dict) -> dict:
    """Sensitivity variants scored on the same cycles as the main analysis, next to the two RSS conditions."""

    conds = ["IK_SSA_RSS", "DIRECT_SSA_RSS"] + SENS_ALL
    if any(mot_path(b.bout_id, c) is None for _, b in eval_bouts().iterrows() for c in SENS_ALL):
        return {"skipped": "run `sensitivity` first"}
    main = pd.read_csv(RESULTS / "cycle_metrics.csv")
    key = ["bout_id", "side", "stride", "coordinate"]
    keep = main[main.paired_complete_all][key].drop_duplicates()
    cm = score(conds)
    cm.attrs.pop("curves")
    cm = cm.merge(keep, on=key, how="inner")
    cm = cm[cm.valid & cm.paired_complete_all]
    _, pl = _levels(cm)
    pl.to_csv(RESULTS / "sensitivity_participant_metrics.csv", index=False)
    agg = _cond_agg(pl)
    agg.to_csv(RESULTS / "sensitivity_condition_aggregate.csv", index=False)
    return agg.set_index(["participant", "condition"])[["r", "rmse", "rmse_centered"]].round(3).pipe(lambda t: {f"{a}|{b}": v for (a, b), v in t.to_dict("index").items()})


# ------------------------------------------------------------------------------------------------- cross-fit
def crossfit(ev: dict) -> dict:
    """Direct method: signs + offsets fitted on the even accepted cycles of a bout and scored on the odd ones
    (and vice versa), versus fitted on all cycles (the reported condition), on identical scored cycles.
    Amplitude assignment is unchanged (it does not use the template)."""

    ref = pd.read_csv(ORIG_MANIFESTS / "reference_template.csv")
    n = int(ev["phase_points"])
    evdf = pd.read_csv(ORIG_MANIFESTS / "gait_events.csv")
    main = pd.read_csv(RESULTS / "cycle_metrics.csv")
    main = main[(main.condition == "DIRECT_SSA_RSS") & main.paired_complete_all]
    rows = []
    for _, b in eval_bouts().iterrows():
        modes = M.load_modes(b.rss_file)
        cyc_all = M._cycles(b.bout_id)
        asg = M.assign(modes, cyc_all)
        ang = M.anatomical(modes, asg)
        acc = evdf[(evdf.bout_id == b.bout_id) & evdf.accepted]
        for fold in (0, 1):
            fit_c = {s: [c for k, c in enumerate(cyc_all[s]) if k % 2 == fold] for s in ("l", "r")}
            sig, curves, ctab = M.fit_signs(ang, fit_c, ref, n)
            off = ctab.set_index("coordinate").offset_deg.to_dict()
            for s in ("l", "r"):
                sacc = acc[acc.side == s].reset_index(drop=True)
                for k, cy in sacc.iterrows():
                    if k % 2 == fold:
                        continue
                    for c in M.COORDS:
                        name = f"{c}_{s}"
                        if name not in off:
                            continue
                        mm = main[(main.bout_id == b.bout_id) & (main.side == s) & (main.stride == cy.stride) & (main.coordinate == name)]
                        if mm.empty:
                            continue
                        y = np.zeros(len(next(iter(ang.values()))))
                        for bt, a, coef in M.JOINT_MODEL[c]:
                            body = bt.format(s=s)
                            if body in ang:
                                y += sig.get((body, a), 1.0) * coef * M.SIDE_FACTOR.get((c, s), 1.0) * np.degrees(ang[body][:, a])
                        y += off[name]
                        g, _ = template(ref, name)
                        m = cycle_metrics(normalise(None, y, int(cy.hs_start), int(cy.hs_end), n), g,
                                          ev["flat_sd_threshold_deg"], ev["rom_ratio_min_reference_rom_deg"])
                        rows.append({"bout_id": b.bout_id, "participant": b.participant, "trial": int(b.trial),
                                     "coordinate": name, "condition": "crossfit", "valid": True, **{k2: m[k2] for k2 in ("r", "rmse", "rmse_centered", "bias", "rom_ratio")}})
                        r0 = mm.iloc[0]
                        rows.append({"bout_id": b.bout_id, "participant": b.participant, "trial": int(b.trial),
                                     "coordinate": name, "condition": "in_sample", "valid": True,
                                     **{k2: r0[k2] for k2 in ("r", "rmse", "rmse_centered", "bias", "rom_ratio")}})
    d = pd.DataFrame(rows)
    d["z"] = fisher(d["r"], ev["fisher_clip_eps"])
    _, pl = _levels(d)
    agg = _cond_agg(pl)
    agg.to_csv(RESULTS / "direct_crossfit.csv", index=False)
    return agg.set_index(["participant", "condition"])[["r", "rmse", "abs_bias"]].round(3).pipe(lambda t: {f"{a}|{b}": v for (a, b), v in t.to_dict("index").items()})


# ------------------------------------------------------------------------------------------------- ranges
def ranges() -> dict:
    """Share of samples at or beyond the generic model's coordinate ranges (IK clamps them; direct does not)."""

    from rgv.paths import MODEL_GENERIC

    osim = os_._osim()
    model = osim.Model(str(MODEL_GENERIC))
    cs = model.getCoordinateSet()
    ev = orig_config()["evaluation"]
    coords = [f"{c}_{s}" for s in ev["sides"] for c in ev["scored_coordinates"]]
    lim = {c: (np.degrees(cs.get(c).getRangeMin()), np.degrees(cs.get(c).getRangeMax())) for c in coords}
    rows = []
    for _, b in eval_bouts().iterrows():
        for cond in config()["order"] + SENS_ALL:
            p = mot_path(b.bout_id, cond)
            if p is None:
                continue
            t = os_.read_mot(p)
            for c in coords:
                if c not in t["columns"]:
                    continue
                y = os_.coordinate_deg(t, c)
                lo, hi = lim[c]
                rows.append({"bout_id": b.bout_id, "participant": b.participant, "condition": cond, "coordinate": c,
                             "range_lo_deg": lo, "range_hi_deg": hi, "n": len(y),
                             "n_at_or_beyond": int(np.sum((y <= lo + 0.01) | (y >= hi - 0.01)))})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "coordinate_range_contact.csv", index=False)
    d["joint"] = d.coordinate.str.replace("_[lr]$", "", regex=True)
    s = d.groupby(["condition", "joint"])[["n", "n_at_or_beyond"]].sum()
    s["pct"] = 100 * s.n_at_or_beyond / s.n
    tab = s.pct.unstack()
    tot = d.groupby("condition")[["n", "n_at_or_beyond"]].sum()
    tab["all"] = 100 * tot.n_at_or_beyond / tot.n
    tab.to_csv(RESULTS / "coordinate_range_contact_summary.csv")
    write_json(RESULTS / "coordinate_ranges_model.json", {c: list(v) for c, v in lim.items()})
    return {"pct_all": tab["all"].round(2).to_dict()}
