"""Stage A: data inventory, sensor/model map, frame audit, reference manifest, code inventory."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import io_inhouse as io
from . import orient, reference, rot
from .paths import (CONFIGS, DATA_ROOT, MANIFESTS, MODEL_GENERIC, REPO, git_revision, read_json, sha256_file,
                    software_versions, write_json)
from .register import (ACCEL_SIGN, ADOPTED, DRAWN, NOMINAL_PROVENANCE, SENSORS, BY_SID, c_nom, expected_swing_sign,
                       expected_up_sensor)


def config() -> dict:
    return read_json(CONFIGS / "frozen_config.json")


def in_scope(b: io.Bout, cfg: dict) -> bool:
    sc = cfg["scope"]
    return b.pid in sc["participants"] and b.terrain == sc["terrain"] and b.condition == sc["condition"]


def data_manifest(cfg: dict) -> pd.DataFrame:
    rows, vrows = [], []
    for b in io.discover():
        r = {"bout_id": b.bout_id, "participant": b.participant, "pid": b.pid, "terrain": b.terrain,
             "condition": b.condition, "trial_folder": b.trial_folder, "session_date": b.date, "trial": b.trial,
             "phase": b.phase, "annotations": b.annotations, "path": str(b.path.relative_to(REPO)),
             "in_scope": in_scope(b, cfg), "sample_rate_hz": io.FS, "gyro_unit": "deg/s", "acc_unit": "m/s^2 (inferred)",
             "timestamp_field": "Timestamp (sample counter)", "magnetometer": "absent", "quaternion_fields": "absent",
             "calibration_recording": "none (cropped walking phases; no static pose)", "optical_files": "none"}
        try:
            df = io.load(b.path)
        except Exception as exc:
            r.update({"n_rows": 0, "load_error": str(exc)})
            rows.append(r)
            continue
        r["n_rows"] = len(df)
        r["duration_s"] = len(df) / io.FS
        r["n_imu_column_groups"] = sum(1 for s in SENSORS if f"{s.device}_GX" in df.columns)
        r.update(io.timestamp_check(df))
        valid = []
        for s in SENSORS:
            v = io.sensor_validity(df, s.device)
            if r["in_scope"]:
                vrows.append({"bout_id": b.bout_id, "sid": s.sid, "device": s.device, **v})
            if v.get("valid"):
                valid.append(s.sid)
        r["n_imus_valid"] = len(valid)
        r["ik_sensors_missing_or_invalid"] = ";".join(s.sid for s in SENSORS if s.in_ik and s.sid not in valid)
        r["gyro_saturated_rows_max"] = max((x.get("gyro_saturated_rows", 0) for x in vrows if x["bout_id"] == b.bout_id), default=0)
        rows.append(r)
    man = pd.DataFrame(rows)
    man.to_csv(MANIFESTS / "data_manifest.csv", index=False)
    pd.DataFrame(vrows).to_csv(MANIFESTS / "sensor_validity.csv", index=False)
    return man


def sensor_model_map() -> pd.DataFrame:
    rows = []
    for s in SENSORS:
        rows.append({"sid": s.sid, "device_columns": s.device, "connection_S2": s.connection, "side": s.side,
                     "sensor_class": s.sclass, "model_body": s.body or "", "in_lower_body_ik": s.in_ik,
                     "ik_label": f"{s.body}_imu_{s.sid.replace('.', '_')}" if s.in_ik else "",
                     "weight_rule": "body total weight 1 split equally among included IMUs" if s.in_ik else "",
                     "attachment_note": {
                         "5.3": "lower back / sacrum, mapped to pelvis (Rajagopal has no lumbar body); not physically verified",
                         "5.1": "hip-region sensor; 3D frame unresolved (2D drawing only) -> not used",
                         "5.2": "hip-region sensor; 3D frame unresolved (2D drawing only) -> not used",
                         "9.3": "upper back; lumbar locked in lower-body IK -> not used",
                     }.get(s.sid, "upper body: secondary, no matched optical coordinates -> not used" if not s.in_ik else "")})
    df = pd.DataFrame(rows)
    df.to_csv(MANIFESTS / "sensor_model_map.csv", index=False)
    return df


def _basis_str(C: np.ndarray) -> str:
    return " | ".join("(" + ",".join(f"{v:+.0f}" if abs(v - round(v)) < 1e-9 else f"{v:+.3f}" for v in C[:, k]) + ")" for k in range(3))


def frame_audit(cfg: dict, man: pd.DataFrame) -> pd.DataFrame:
    """Static audit of every nominal frame + accelerometer-sign consistency evidence from the in-scope data."""

    rows = []
    for s in SENSORS:
        Cd = DRAWN.get(s.sclass)
        Ca = ADOPTED.get(s.sclass)
        r = {"sid": s.sid, "model_body": s.body or "", "sensor_class": s.sclass,
             "basis_frame": "OpenSim body frame (+X anterior, +Y superior, +Z right)",
             "drawn_basis_cols_xyz": _basis_str(Cd) if Cd is not None else "not determined (2D drawing only)",
             "drawn_det": float(np.linalg.det(Cd)) if Cd is not None else np.nan,
             "adopted_basis_cols_xyz": _basis_str(Ca) if Ca is not None else "unresolved",
             "adopted_det": float(np.linalg.det(Ca)) if Ca is not None else np.nan,
             "adopted_orthogonality_error": float(np.max(np.abs(Ca.T @ Ca - np.eye(3)))) if Ca is not None else np.nan,
             "data_convention": f"gyro deg/s right-handed (owner sketch); accel m/s^2 reading = {ACCEL_SIGN:+.0f} x specific force (README)",
             "provenance": NOMINAL_PROVENANCE.get(s.sclass, "UNRESOLVED: exact 3D transform not determinable from the 2D drawing"),
             "status": "resolved" if Ca is not None else "unresolved (not used in IK)"}
        rows.append(r)
    audit = pd.DataFrame(rows)
    # accelerometer-sign evidence: for each sensor, angle between measured up (both sign hypotheses) and the DRAWN up axis
    ev = []
    scope = man[man.in_scope & (man.n_rows > 0)]
    for _, b in scope.iterrows():
        df = io.load(REPO / b.path)
        for s in SENSORS:
            if s.sclass not in DRAWN:
                continue
            arr = io.sensor_arrays(df, s.device)
            if arr is None or not io.sensor_validity(df, s.device).get("valid"):
                continue
            acc, gyr = arr
            if s.sclass.startswith("foot"):
                m, nq = orient.stance_up(np.nan_to_num(acc), np.nan_to_num(gyr))
                if m is None:
                    continue
                m = m / ACCEL_SIGN  # stance_up applies ACCEL_SIGN; undo to get the raw mean direction
            else:
                m = np.nanmean(acc, axis=0)
                m = m / np.linalg.norm(m)
            up_drawn = DRAWN[s.sclass].T @ np.array([0.0, 1.0, 0.0])
            ev.append({"bout_id": b.bout_id, "sid": s.sid, "sensor_class": s.sclass,
                       "angle_drawn_up_if_standard_sign_deg": float(np.degrees(np.arccos(np.clip(m @ up_drawn, -1, 1)))),
                       "angle_drawn_up_if_reversed_sign_deg": float(np.degrees(np.arccos(np.clip(-m @ up_drawn, -1, 1))))})
    ev = pd.DataFrame(ev)
    ev.to_csv(MANIFESTS / "accel_sign_evidence.csv", index=False)
    summ = ev.groupby("sensor_class")[["angle_drawn_up_if_standard_sign_deg", "angle_drawn_up_if_reversed_sign_deg"]].median()
    summ["n_bout_sensor"] = ev.groupby("sensor_class").size()
    summ.to_csv(MANIFESTS / "accel_sign_evidence_summary.csv")
    audit.to_csv(MANIFESTS / "frame_audit.csv", index=False)
    return audit


def reference_manifest(cfg: dict) -> None:
    tab, manifest = reference.build(cfg["reference"]["speed"])
    tab.to_csv(MANIFESTS / "reference_template.csv", index=False)
    write_json(MANIFESTS / "reference_manifest.json", manifest)


def code_inventory(cfg: dict) -> None:
    src = {
        "rss_package_revision": git_revision(),
        "software": software_versions(),
        "reused_without_modification": {
            "rss.realdata_pipeline._integrate_gyro": "deg/s->rad/s, non-finite repair, componentwise cumulative integral",
            "rss.ssa_preprocessing.apply_ssa_preprocessing": "per-channel SSA drift removal, L = 2 fs default",
            "rss.model.integrated_body_angles_to_quaternions": "right-multiplied quaternion exponential integration (eq. 4)",
            "rss.solver.fit_rss / RSSConfig": "RSS with zero-lag cross-correlation loss, Adam 200 epochs, lr 0.1->1e-5, SO(3)",
            "rss.imu_input._normalize_imu_column_names": "header normalisation",
            "opensim 4.6 IMUInverseKinematicsTool": "OpenSense IMU IK (vendored wheel RSS_GS/_deps/.../opensim_pkg)",
        },
        "written_for_this_protocol": {
            "rgv.events": "shank-gyro heel-strike detector (existing gait_analysis segmentation is valley-to-valley on RSS proxies, no heel strikes)",
            "rgv.register": "sensor register + audited nominal frames",
            "rgv.rssfit / rgv.assign": "restart loop, adapter C_hat = P A C_nom, frozen assignment rules",
            "rgv.opensense": "explicit-offset model builder (no IMUPlacer)",
        },
        "rss_settings": cfg["rss"], "ssa_settings": cfg["ssa"],
        "model_file": str(MODEL_GENERIC), "model_sha256": sha256_file(MODEL_GENERIC),
        "inputs_not_on_disk": {
            "S1 Scanned_20261124-0853.pdf": "not found anywhere on this machine; requirements taken from the protocol transcription",
            "S2 Orbix_Sensor_Placement_UPDATED.pdf": "not found; protocol Appendix A reproduces its axis figure (used). Related: ../RMD/Documents/Orbix_Sensor_Placement_FINAL.pdf (mapping), ../RMD/Documents/Sensor_Mounting_Specification.md v0.3 (owner answers 2026-10-11)",
        },
    }
    write_json(MANIFESTS / "code_inventory.json", src)


def run() -> dict:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    cfg = config()
    man = data_manifest(cfg)
    sensor_model_map()
    frame_audit(cfg, man)
    reference_manifest(cfg)
    code_inventory(cfg)
    return {"n_files": int(len(man)), "n_in_scope": int(man.in_scope.sum())}
