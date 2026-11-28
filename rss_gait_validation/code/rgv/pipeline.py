"""Stages: prepare (events + splits + sensor inclusion), calibrate (RSS + assignment), ik (all branches)."""

from __future__ import annotations

import json
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import assign, events, io_inhouse as io, orient, rot, rssfit
from .inventory import config, in_scope
from .paths import LOGS, MANIFESTS, PROCESSED, REPO, RESULTS, read_json, write_json
from .register import (BY_SID, EVENT_SENSORS, IK_SENSORS, body_weights, c_nom, expected_swing_sign, expected_up_sensor,
                       ik_label)

BRANCHES = {  # branch -> (orientation table, model offsets)
    "P1": ("raw", "nom"), "P2": ("ssa", "nom"), "P3": ("ssa", "chat"),
    "P3n": ("ssa", "chat_n"), "P3h": ("ssa_h", "chat"), "P4": ("raw", "chat_raw"),
    "P2g": ("gssa", "nom"), "P3g": ("gssa", "chat_g"),
}
PRIMARY = ["P1", "P2", "P3"]


def log_failure(stage: str, item: str, err: str) -> None:
    f = RESULTS / "runtime_failures.csv"
    new = not f.exists()
    with open(f, "a") as fh:
        if new:
            fh.write("time,stage,item,error\n")
        fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},{stage},{item},\"{err.replace(chr(34), chr(39))[:500]}\"\n")


# ------------------------------------------------------------------------------------------------ prepare
def _bout_events(df: pd.DataFrame, valid: set, cfg: dict) -> dict:
    out = {}
    for side, cands in EVENT_SENSORS.items():
        chosen = None
        for sid in cands:
            if sid not in valid:
                continue
            g = io.sensor_arrays(df, BY_SID[sid].device)[1]
            g = np.nan_to_num(g)
            if orient.swing_sign(g) != expected_swing_sign(sid):
                continue
            chosen = (sid, g)
            break
        if chosen is None:
            out[side] = {"sensor": None, "strides": []}
            continue
        sid, g = chosen
        det = events.detect(g, sid, cfg["events"])
        out[side] = {"sensor": sid, "hs": det["hs"].tolist(), "to": det["to"].tolist(),
                     "strides": events.strides(det["hs"], det["to"], len(g), cfg["events"])}
    return out


def prepare() -> dict:
    cfg = config()
    man = pd.read_csv(MANIFESTS / "data_manifest.csv", dtype={"trial_folder": str})
    rx = re.compile(cfg["bout_rules"]["exclude_annotation_regex"], re.I)
    rows_split, rows_ev, rows_sens = [], [], []
    sessions = {}
    for _, b in man[man.in_scope].iterrows():
        reason = []
        if b.n_rows / io.FS < cfg["bout_rules"]["min_duration_s"]:
            reason.append("shorter_than_min_duration")
        if isinstance(b.annotations, str) and rx.search(b.annotations):
            reason.append(f"annotated_fault:{b.annotations}")
        sid_session = f"{b.pid}_{b.session_date}"
        rec = {"bout_id": b.bout_id, "session_id": sid_session, "participant": b.pid, "session_date": b.session_date,
               "trial": b.trial, "phase": b.phase, "path": b.path, "n_rows": b.n_rows, "excluded": bool(reason),
               "exclusion_reason": ";".join(reason)}
        if not reason:
            df = io.load(REPO / b.path)
            valid = {s.sid for s in IK_SENSORS if io.sensor_validity(df, s.device).get("valid")}
            ev = _bout_events(df, valid, cfg)
            rec["valid_ik_sensors"] = ";".join(sorted(valid))
            for side in ("l", "r"):
                rec[f"event_sensor_{side}"] = ev[side]["sensor"]
                rec[f"accepted_strides_{side}"] = sum(1 for s in ev[side]["strides"] if s["accepted"])
                for k, st in enumerate(ev[side]["strides"]):
                    rows_ev.append({"bout_id": b.bout_id, "session_id": sid_session, "side": side, "stride": k,
                                    "event_sensor": ev[side]["sensor"], **st,
                                    "hs_start_s": st["hs_start"] / io.FS, "hs_end_s": st["hs_end"] / io.FS})
            sessions.setdefault(sid_session, []).append(rec)
        rows_split.append(rec)
    # calibration bout per session
    for sess, recs in sessions.items():
        recs.sort(key=lambda r: (r["trial"] if r["trial"] == r["trial"] else 0, r["phase"] if r["phase"] == r["phase"] else 0))
        cal = next((r for r in recs if min(r["accepted_strides_l"], r["accepted_strides_r"]) >= cfg["calibration_rule"]["min_strides_per_side"]), None)
        for r in recs:
            r["role"] = "calibration" if r is cal else "evaluation"
        if cal is None:
            for r in recs:
                r["role"] = "evaluation_no_calibration_available"
    for r in rows_split:
        if r["excluded"]:
            r["role"] = "excluded"
    split = pd.DataFrame(rows_split)
    split.to_csv(MANIFESTS / "split_manifest.csv", index=False)
    evdf = pd.DataFrame(rows_ev)
    evdf.to_csv(MANIFESTS / "gait_events.csv", index=False)
    # sensor inclusion per session from the calibration bout (IMU-only checks)
    for sess, recs in sessions.items():
        cal = next((r for r in recs if r["role"] == "calibration"), None)
        if cal is None:
            continue
        df = io.load(REPO / cal["path"])
        for s in IK_SENSORS:
            v = io.sensor_validity(df, s.device)
            row = {"session_id": sess, "calibration_bout": cal["bout_id"], "sid": s.sid, "body": s.body,
                   "valid_in_calibration": bool(v.get("valid")), "validity_reason": v.get("reason", "")}
            reasons, warns = [], []
            if not v.get("valid"):
                reasons.append(f"invalid:{v.get('reason')}")
            else:
                acc, gyr = (np.nan_to_num(a) for a in io.sensor_arrays(df, s.device))
                if s.sclass.startswith("foot"):
                    up, nq = orient.stance_up(acc, gyr)
                    row["gravity_source"] = f"quiet samples n={nq}"
                else:
                    up = orient.walking_mean_up(acc)
                    row["gravity_source"] = "whole-bout mean"
                if up is None:
                    reasons.append("no_quiet_samples_for_gravity_check")
                else:
                    ang = float(np.degrees(np.arccos(np.clip(up @ expected_up_sensor(s.sid), -1, 1))))
                    row["gravity_angle_to_nominal_up_deg"] = ang
                    row["measured_up_sensor"] = json.dumps(np.round(up, 3).tolist())
                    if ang > cfg["sensor_rules"]["exclude_if_gravity_angle_deg_gt"]:
                        reasons.append(f"gravity_angle_{ang:.0f}deg")
                    elif ang > cfg["sensor_rules"]["warn_if_gravity_angle_deg_gt"]:
                        warns.append(f"gravity_angle_{ang:.0f}deg")
                exp = expected_swing_sign(s.sid)
                if exp is not None:
                    obs = orient.swing_sign(gyr)
                    row["swing_sign_expected"], row["swing_sign_observed"] = exp, obs
                    if obs != exp:
                        reasons.append("swing_sign_contradicts_nominal_z")
            row["included"] = not reasons
            row["exclusion_reason"] = ";".join(reasons)
            row["warning"] = ";".join(warns)
            rows_sens.append(row)
    sens = pd.DataFrame(rows_sens)
    sens.to_csv(MANIFESTS / "sensor_inclusion.csv", index=False)
    return {"n_bouts": len(split), "roles": split.role.value_counts().to_dict(), "n_events": len(evdf)}


# ---------------------------------------------------------------------------------------------- calibrate
def _rss_job(args):
    sess, sid, variant, path, cal_cycles, cfg = args
    import torch

    torch.set_num_threads(1)
    from .paths import activate

    activate()
    df = io.load(REPO / path)
    st = orient.process_sensor(df, sid, BY_SID[sid].device, cfg["ssa"])
    C = c_nom(sid)
    chans = C @ {"ssa": st.c_ssa, "raw": st.c_raw, "gssa": st.c_gssa}[variant]
    rows = rssfit.fit_restarts(chans, cfg["rss"], int(cfg["rss"]["n_restarts"]), int(cfg["rss"]["restart_seed"]))
    best = rssfit.select(rows)
    spread = rssfit.spread_deg(rows, best)
    A = np.asarray(rows[best]["A"])
    amps = assign.cycle_amplitudes(rows[best]["source_angles"], cal_cycles) if cal_cycles else None
    body = BY_SID[sid].body
    adm = float(cfg["assignment"]["admissible_max_deg"])
    a_primary = assign.choose(A, body, amps, cfg["assignment"]["primary_rule"], adm)
    a_sens = assign.choose(A, body, amps, cfg["assignment"]["sensitivity_rule"], adm)
    exc = orient.rotvec_excitation({"ssa": st.q_ssa, "raw": st.q_p1, "gssa": st.q_gssa}[variant], C)
    for r in rows:
        r.pop("source_angles", None)
    out = {"session_id": sess, "sid": sid, "body": body, "variant": variant, "C_nom": C.tolist(),
           "restarts": rows, "selected_restart": best, "spread_deg": spread, "A": A.tolist(),
           "assignment_primary": a_primary, "assignment_sensitivity": a_sens,
           "C_hat_primary": rssfit.c_hat(np.asarray(a_primary["P"]), A, C).tolist(),
           "C_hat_sensitivity": rssfit.c_hat(np.asarray(a_sens["P"]), A, C).tolist(),
           "excitation_eig_deg2": exc, "ssa_diag": st.ssa_diag}
    for key in ("C_hat_primary", "C_hat_sensitivity"):
        ok, orth, det = rot.is_proper_rotation(np.asarray(out[key]), float(cfg["rss"]["proper_tolerance"]))
        out[f"{key}_proper"], out[f"{key}_orth_err"], out[f"{key}_det"] = ok, orth, det
        out[f"{key}_angle_from_nominal_deg"] = float(rot.geodesic_deg(np.asarray(out[key]), C))
    return out


def calibrate(workers: int = 24, sessions_only: list[str] | None = None) -> dict:
    cfg = config()
    split = pd.read_csv(MANIFESTS / "split_manifest.csv")
    sens = pd.read_csv(MANIFESTS / "sensor_inclusion.csv", dtype={"sid": str})
    evdf = pd.read_csv(MANIFESTS / "gait_events.csv")
    jobs = []
    for _, cal in split[split.role == "calibration"].iterrows():
        if sessions_only and cal.session_id not in sessions_only:
            continue
        inc = sens[(sens.session_id == cal.session_id) & sens.included]
        for sid in inc.sid:
            side = BY_SID[sid].side if BY_SID[sid].side in ("l", "r") else "l"
            e = evdf[(evdf.bout_id == cal.bout_id) & (evdf.side == side) & evdf.accepted]
            cyc = list(zip(e.hs_start.astype(int), e.hs_end.astype(int)))
            for variant in ("ssa", "raw", "gssa"):
                jobs.append((cal.session_id, sid, variant, cal.path, cyc, cfg))
    outdir = PROCESSED / "rss"
    outdir.mkdir(parents=True, exist_ok=True)
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_rss_job, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
                write_json(outdir / f"{j[0]}__{j[1]}__{j[2]}.json", r)
                done += 1
            except Exception:
                log_failure("calibrate", f"{j[0]}/{j[1]}/{j[2]}", traceback.format_exc())
    # combined machine-readable matrices file
    allm = {}
    for p in sorted(outdir.glob("*.json")):
        r = read_json(p)
        allm.setdefault(r["session_id"], {}).setdefault(r["sid"], {})[r["variant"]] = {
            k: r[k] for k in ("C_nom", "A", "selected_restart", "spread_deg", "assignment_primary", "assignment_sensitivity",
                              "C_hat_primary", "C_hat_sensitivity", "C_hat_primary_angle_from_nominal_deg",
                              "C_hat_sensitivity_angle_from_nominal_deg", "C_hat_primary_proper", "excitation_eig_deg2")}
        allm[r["session_id"]][r["sid"]][r["variant"]]["restart_losses"] = [x["best_loss"] for x in r["restarts"]]
    write_json(RESULTS / "rss_matrices.json", {"convention": "A maps nominal-body coords to source coords; P = R_BU; C_hat = P A C_nom (R_BS); body frame = OpenSim (+X ant, +Y sup, +Z right)", "sessions": allm})
    return {"jobs": len(jobs), "done": done}


# --------------------------------------------------------------------------------------------- orientation
def _tilt(Cm: np.ndarray, up_S: np.ndarray) -> np.ndarray:
    return rot.minimal_rotation(Cm @ up_S, np.array([0.0, 1.0, 0.0]))


def build_tables(df: pd.DataFrame, sids: list[str], chat: dict[str, np.ndarray], cfg: dict) -> tuple[dict, dict]:
    """Orientation tables (label -> (T,4) quaternion of R_OS) for 'raw', 'ssa', 'ssa_h' + per-sensor diagnostics."""

    tabs = {"raw": {}, "ssa": {}, "ssa_h": {}, "gssa": {}}
    diag = {}
    win = float(cfg["orientation"]["gravity_window_s"])
    for sid in sids:
        st = orient.process_sensor(df, sid, BY_SID[sid].device, cfg["ssa"])
        C = c_nom(sid)
        lab = ik_label(sid)
        up_raw = orient.up_vector_at_start(st.q_p1, st.acc, win)
        up_ssa = orient.up_vector_at_start(st.q_ssa, st.acc, win)
        up_g = orient.up_vector_at_start(st.q_gssa, st.acc, win)
        R_raw = _tilt(C, up_raw) @ C
        R_ssa = _tilt(C, up_ssa) @ C
        R_g = _tilt(C, up_g) @ C
        tabs["raw"][lab] = rot.qcontinuous(rot.R_to_q(R_raw @ rot.q_to_R(st.q_p1)))
        tabs["ssa"][lab] = rot.qcontinuous(rot.R_to_q(R_ssa @ rot.q_to_R(st.q_ssa)))
        tabs["gssa"][lab] = rot.qcontinuous(rot.R_to_q(R_g @ rot.q_to_R(st.q_gssa)))
        if sid in chat:
            Ch = chat[sid]
            R_h = _tilt(Ch, up_ssa) @ Ch
            tabs["ssa_h"][lab] = rot.qcontinuous(rot.R_to_q(R_h @ rot.q_to_R(st.q_ssa)))
        else:
            tabs["ssa_h"][lab] = tabs["ssa"][lab]
        flat = {k: v for k, v in st.ssa_diag.items() if not isinstance(v, dict)}
        flat.update({f"ossa_{k}": v for k, v in st.ssa_diag["orientation_ssa"].items()})
        flat.update({f"gssa_{k}": v for k, v in st.ssa_diag["existing_ssa"].items()})
        diag[sid] = {**flat, "up_raw": up_raw.tolist(), "up_ssa": up_ssa.tolist(), "repaired_rows": st.repaired_rows,
                     "p1_end_minus_ssa_end_deg": float(rot.q_angle_deg(st.q_p1[-1], st.q_ssa[-1])),
                     "unit_norm_max_dev": float(max(np.max(np.abs(np.linalg.norm(t[lab], axis=1) - 1)) for t in tabs.values()))}
    return tabs, diag


def session_models(sess: str, sids: list[str], cfg: dict) -> dict[str, Path]:
    from . import opensense as os_

    mats = read_json(RESULTS / "rss_matrices.json")["sessions"].get(sess, {})
    mdir = PROCESSED / sess / "models"
    out = {}
    specs = {"nom": None, "chat": ("ssa", "C_hat_primary"), "chat_n": ("ssa", "C_hat_sensitivity"),
             "chat_raw": ("raw", "C_hat_primary"), "chat_g": ("gssa", "C_hat_primary")}
    for name, spec in specs.items():
        offs = {}
        for sid in sids:
            if spec is None or sid not in mats or spec[0] not in mats[sid]:
                R = c_nom(sid)
            else:
                R = np.asarray(mats[sid][spec[0]][spec[1]])
            offs[ik_label(sid)] = (BY_SID[sid].body, R)
        p = mdir / f"model_{name}.osim"
        if not p.exists():
            os_.build_model(offs, p)
        out[name] = p
    return out


def _ik_job(args):
    bout_id, branch, model_path, sto_path, weights, t_end, outdir, acc = args
    from .paths import activate

    activate()
    from . import opensense as os_

    t0 = time.perf_counter()
    tab = os_.run_ik(Path(model_path), Path(sto_path), Path(outdir), weights, (0.0, t_end), acc)
    return {"bout_id": bout_id, "branch": branch, "runtime_s": time.perf_counter() - t0, "mot": tab["mot_path"]}


def ik(workers: int = 40, bouts_only: list[str] | None = None, branches: list[str] | None = None) -> dict:
    from . import opensense as os_

    cfg = config()
    split = pd.read_csv(MANIFESTS / "split_manifest.csv")
    sens = pd.read_csv(MANIFESTS / "sensor_inclusion.csv", dtype={"sid": str})
    mats = read_json(RESULTS / "rss_matrices.json")["sessions"]
    branches = branches or list(BRANCHES)
    jobs, diag_rows = [], []
    for _, b in split[split.role == "evaluation"].iterrows():
        if bouts_only and b.bout_id not in bouts_only:
            continue
        inc = sens[(sens.session_id == b.session_id) & sens.included].sid.tolist()
        valid = set(str(b.valid_ik_sensors).split(";"))
        sids = [s for s in inc if s in valid]
        if not sids:
            continue
        df = io.load(REPO / b.path)
        chat = {sid: np.asarray(mats[b.session_id][sid]["ssa"]["C_hat_primary"]) for sid in sids
                if sid in mats.get(b.session_id, {}) and "ssa" in mats[b.session_id][sid]}
        tabs, diag = build_tables(df, sids, chat, cfg)
        for sid, d in diag.items():
            diag_rows.append({"bout_id": b.bout_id, "sid": sid, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in d.items()}})
        bdir = PROCESSED / b.session_id / b.bout_id
        T = len(df)
        tt = np.arange(T) / io.FS
        stos = {}
        for name, tab in tabs.items():
            p = bdir / f"orientations_{name}.sto"
            os_.write_orientation_sto(p, tt, tab, io.FS)
            stos[name] = p
        models = session_models(b.session_id, sids, cfg)
        w = {ik_label(s): wt for s, wt in body_weights(sids).items()}
        for br in branches:
            tname, mname = BRANCHES[br]
            od = RESULTS / "ik" / b.bout_id / br
            if any(od.glob("*.mot")):
                continue
            jobs.append((b.bout_id, br, str(models[mname]), str(stos[tname]), w, float(tt[-1]), str(od), float(cfg["ik"]["accuracy"])))
        write_json(bdir / "ik_sensor_set.json", {"sensors": sids, "weights": w})
    if diag_rows:
        f = RESULTS / "signal_diagnostics.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        new = pd.DataFrame(diag_rows)
        if not old.empty:
            old = old[~old.bout_id.isin(new.bout_id.unique())]
        pd.concat([old, new]).to_csv(f, index=False)
    rt = []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_ik_job, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                rt.append(f.result())
            except Exception:
                log_failure("ik", f"{j[0]}/{j[1]}", traceback.format_exc())
    if rt:
        f = RESULTS / "ik_runtimes.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(rt)]).to_csv(f, index=False)
    return {"jobs": len(jobs), "done": len(rt)}
