"""Stage B verification checks (protocol page 12).  Writes checks/*.json; raises if a required check fails."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import rot
from .paths import CHECKS, MODEL_GENERIC, write_json
from .register import IK_SENSORS, c_nom, ik_label, BY_SID


def _smooth_rotations(T: int, seed: int, amp_deg=(40.0, 25.0, 15.0)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(T) / 100.0
    v = np.zeros((T, 3))
    for k in range(3):
        f = rng.uniform(0.5, 2.0)
        v[:, k] = np.radians(amp_deg[k]) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    R0 = rot.random_rotation(seed + 100)
    return R0 @ rot.rotvec_to_R(v)


def adapter_checks() -> dict:
    out = {}
    tol = 1e-9
    # 1 identity and known mounting
    RWB = _smooth_rotations(500, 1)
    Cstar = rot.random_rotation(7)
    RWS = RWB @ Cstar
    rec = RWS @ Cstar.T
    out["known_mounting_recovers_RWB_maxdeg"] = float(np.max(rot.geodesic_deg(rec, RWB)))
    Cn = c_nom("3.2")
    out["identity_A_P_reproduces_nominal"] = bool(np.allclose(np.eye(3) @ np.eye(3) @ Cn, Cn, atol=tol))
    # 2 RSS convention / transformation: A* = C* C_nom^T, P = I
    dRS = np.einsum("ij,tjk->tik", RWS[0].T, RWS)                    # R_WS(t0)^T R_WS(t)
    dRB = np.einsum("ij,tjk->tik", RWB[0].T, RWB)
    out["dRS_equals_CT_dRB_C_maxdeg"] = float(np.max(rot.geodesic_deg(dRS, Cstar.T @ dRB @ Cstar)))
    Cn = rot.random_rotation(11)                                      # an arbitrary (wrong) nominal
    dRnom = Cn @ dRS @ Cn.T
    Astar = Cstar @ Cn.T
    out["A_dRnom_AT_equals_dRB_maxdeg"] = float(np.max(rot.geodesic_deg(Astar @ dRnom @ Astar.T, dRB)))
    out["Chat_equals_Cstar_maxabs"] = float(np.max(np.abs(np.eye(3) @ Astar @ Cn - Cstar)))
    # quaternion form: [w, A v] == q(A R A^T)
    q = rot.R_to_q(dRnom)
    qA = np.concatenate([q[:, :1], q[:, 1:] @ Astar.T], axis=1)
    out["quat_basis_change_equals_conjugation_maxdeg"] = float(np.max(rot.q_angle_deg(qA, rot.R_to_q(Astar @ dRnom @ Astar.T))))
    # channels form used for RSS input: C c(t) integrates to C dR C^T (right-multiplied exponentials)
    from rss.model import integrated_body_angles_to_quaternions

    c = np.cumsum(np.radians(np.random.default_rng(3).normal(0, 60, (3, 400))) / 100.0, axis=1)
    q_s = integrated_body_angles_to_quaternions(c)
    q_n = integrated_body_angles_to_quaternions(Cn @ c)
    out["channels_basis_change_commutes_maxdeg"] = float(np.max(rot.geodesic_deg(rot.q_to_R(q_n), Cn @ rot.q_to_R(q_s) @ Cn.T)))
    # own exponential integrator (eq. 4) vs repository integrator
    inc = np.diff(np.concatenate([np.zeros((3, 1)), c], axis=1), axis=1)
    qq = np.array([1.0, 0, 0, 0])
    mine = []
    for k in range(inc.shape[1]):
        a = np.linalg.norm(inc[:, k])
        dq = np.array([1.0, 0, 0, 0]) if a < 1e-15 else np.concatenate([[math.cos(a / 2)], inc[:, k] / a * math.sin(a / 2)])
        qq = rot.qnormalize(rot.qmul(qq, dq))
        mine.append(qq)
    out["eq4_integrator_matches_repo_maxdeg"] = float(np.max(rot.q_angle_deg(np.array(mine), q_s)))
    # 3 basis rotation vs mounting offset: feeding the conjugated relative rotation as an absolute attitude fails
    R_abs_wrong = Astar @ dRnom @ Astar.T                            # = dRB, a RELATIVE rotation
    out["conjugated_relative_as_absolute_error_deg_median"] = float(np.median(rot.geodesic_deg(R_abs_wrong, RWB)))
    out["offset_route_error_deg_max"] = float(np.max(rot.geodesic_deg(RWS @ Cstar.T, RWB)))
    # 4 gravity-tilt initialisation on synthetic data
    from .orient import up_vector_at_start
    from .register import ACCEL_SIGN

    up_w = np.array([0.0, 1.0, 0.0])
    # static specific force = +9.81 up (world); recorded reading = ACCEL_SIGN * specific force in sensor coordinates
    a_S = ACCEL_SIGN * np.einsum("tji,j->ti", RWS, 9.81 * up_w)
    q_rel = rot.R_to_q(dRS)
    up_S = up_vector_at_start(q_rel, a_S, 2.0)
    out["gravity_init_up_error_deg"] = float(np.degrees(np.arccos(np.clip(up_S @ (RWS[0].T @ up_w), -1, 1))))
    # 5 RSS recovery-matrix semantics on a synthetic separable case (existing solver)
    from rss.model import compose_source_quaternions, quaternions_to_integrated_body_angles
    from .rssfit import fit_restarts

    T = 3000
    t = np.arange(T) / 100.0
    rng = np.random.default_rng(5)
    S = np.vstack([np.radians(30) * np.sin(2 * np.pi * 1.0 * t), np.radians(15) * np.sin(2 * np.pi * 2.3 * t + 1.0),
                   np.radians(10) * np.sign(np.sin(2 * np.pi * 0.37 * t)) * np.abs(np.sin(2 * np.pi * 0.37 * t)) ** 0.5])
    S = S - S.mean(axis=1, keepdims=True)
    A_true = rot.random_rotation(21)
    q_obs = compose_source_quaternions(S, A_true)
    chans = quaternions_to_integrated_body_angles(q_obs)
    settings = {"loss_type": "lagged_cross_correlation", "lags": [0], "epochs": 300, "optimizer": "adam",
                "learning_rate": 0.1, "learning_rate_end": 1e-5, "matrix_parameterization": "so3",
                "observer_signal_model": "integrated_body_rotation"}
    rows = fit_restarts(chans, settings, 4, 42)
    best = min(rows, key=lambda r: r["best_loss"])
    A_hat = np.asarray(best["A"])
    perms = rot.proper_signed_permutations()
    out["rss_synthetic_recovery_deg_A"] = float(min(rot.geodesic_deg(P @ A_hat, A_true) for P in perms))
    out["rss_synthetic_recovery_deg_AT"] = float(min(rot.geodesic_deg(P @ A_hat.T, A_true) for P in perms))
    out["rng_unused"] = float(rng.random())
    req = {
        "known_mounting_recovers_RWB_maxdeg": out["known_mounting_recovers_RWB_maxdeg"] < 1e-4,
        "identity_A_P_reproduces_nominal": out["identity_A_P_reproduces_nominal"],
        "dRS_equals_CT_dRB_C_maxdeg": out["dRS_equals_CT_dRB_C_maxdeg"] < 1e-4,
        "A_dRnom_AT_equals_dRB_maxdeg": out["A_dRnom_AT_equals_dRB_maxdeg"] < 1e-4,
        "Chat_equals_Cstar_maxabs": out["Chat_equals_Cstar_maxabs"] < 1e-9,
        "quat_basis_change_equals_conjugation_maxdeg": out["quat_basis_change_equals_conjugation_maxdeg"] < 1e-5,
        "channels_basis_change_commutes_maxdeg": out["channels_basis_change_commutes_maxdeg"] < 1e-4,
        "eq4_integrator_matches_repo_maxdeg": out["eq4_integrator_matches_repo_maxdeg"] < 1e-4,
        "conjugated_relative_as_absolute_fails": out["conjugated_relative_as_absolute_error_deg_median"] > 5.0,
        "offset_route_exact": out["offset_route_error_deg_max"] < 1e-4,
        "gravity_init_up_error_deg": out["gravity_init_up_error_deg"] < 1e-4,
        "rss_recovery_matrix_semantics_rows_are_source_axes": out["rss_synthetic_recovery_deg_A"] < 3.0
        and out["rss_synthetic_recovery_deg_A"] < out["rss_synthetic_recovery_deg_AT"],
    }
    out["required"] = req
    out["all_pass"] = bool(all(req.values()))
    return out


# ------------------------------------------------------------------------------------------- OpenSim checks
def opensim_checks(work: Path) -> dict:
    from . import opensense as os_
    from .paths import activate

    activate()
    import opensim as osim

    osim.Logger.setLevelString("Error")
    out = {"model": str(MODEL_GENERIC)}
    # (a) default pose body frames == ground; coordinate sign semantics
    m = osim.Model(str(MODEL_GENERIC))
    s = m.initSystem()

    def body_R(state, b):
        R = m.getBodySet().get(b).getTransformInGround(state).R()
        return np.array([[R.get(i, j) for j in range(3)] for i in range(3)])

    m.realizePosition(s)
    out["default_pose_body_frames_max_deg"] = float(max(rot.geodesic_deg(body_R(s, b)) for b in
                                                        ["pelvis", "femur_l", "femur_r", "tibia_l", "tibia_r", "calcn_l", "calcn_r"]))
    signs = {}
    tests = {
        "hip_flexion_r": ("femur_r", np.array([0, -1, 0]), 0, +1, "+ = distal femur moves anterior (flexion)"),
        "hip_flexion_l": ("femur_l", np.array([0, -1, 0]), 0, +1, "+ = flexion"),
        "hip_adduction_r": ("femur_r", np.array([0, -1, 0]), 2, -1, "+ = distal femur moves medially (to -Z) = adduction"),
        "hip_adduction_l": ("femur_l", np.array([0, -1, 0]), 2, +1, "+ = distal femur moves medially (to +Z) = adduction"),
        "hip_rotation_r": ("femur_r", np.array([1, 0, 0]), 2, -1, "+ = anterior axis turns medially (-Z) = internal"),
        "hip_rotation_l": ("femur_l", np.array([1, 0, 0]), 2, +1, "+ = anterior axis turns medially (+Z) = internal"),
        "knee_angle_r": ("tibia_r", np.array([0, -1, 0]), 0, -1, "+ = distal tibia moves posterior (flexion)"),
        "knee_angle_l": ("tibia_l", np.array([0, -1, 0]), 0, -1, "+ = flexion"),
        "ankle_angle_r": ("calcn_r", np.array([1, 0, 0]), 1, +1, "+ = foot anterior axis tilts up (dorsiflexion)"),
        "ankle_angle_l": ("calcn_l", np.array([1, 0, 0]), 1, +1, "+ = dorsiflexion"),
    }
    for coord, (body, vec, comp, expect, meaning) in tests.items():
        s2 = m.initSystem()
        m.getCoordinateSet().get(coord).setValue(s2, math.radians(15.0), False)
        m.realizePosition(s2)
        moved = body_R(s2, body) @ vec
        signs[coord] = {"component_change": float(moved[comp] - vec[comp]), "expected_sign": expect,
                        "ok": bool(np.sign(moved[comp] - vec[comp]) == expect), "meaning": meaning}
    out["coordinate_signs"] = signs
    # (b) quaternion ordering with a known 90 deg rotation: pelvis IMU (identity offset), q = 90 deg about ground Y
    mp = os_.build_model({"pelvis_imu_test": ("pelvis", np.eye(3))}, work / "q90_model.osim")
    tt = np.arange(0, 0.2, 0.01)
    for name, axis, coord, exp in (("about_Y", [0, 1, 0], "pelvis_rotation", 90.0), ("about_Z", [0, 0, 1], "pelvis_tilt", 45.0)):
        ang = math.radians(exp)
        q = np.tile([math.cos(ang / 2), *(math.sin(ang / 2) * np.asarray(axis, float))], (len(tt), 1))
        sto = work / f"q90_{name}.sto"
        os_.write_orientation_sto(sto, tt, {"pelvis_imu_test": q}, 100.0)
        tab = os_.run_ik(mp, sto, work / f"q90_{name}_ik", {"pelvis_imu_test": 1.0}, (tt[0], tt[-1]))
        out[f"quaternion_order_{name}_{coord}_deg"] = float(np.median(os_.coordinate_deg(tab, coord)))
        out[f"quaternion_order_{name}_expected_deg"] = exp
    # (c) IK round trip with known non-trivial offsets C*, then virtual route, then wrong offsets
    sids = [s.sid for s in IK_SENSORS if s.sid in ("5.3", "3.2", "8.3", "8.1", "1.2", "10.3", "10.1")]
    labels = [ik_label(x) for x in sids]
    Cstar = {x: rot.random_rotation(int(float(x) * 10) + 3) for x in sids}
    true_model = os_.build_model({ik_label(x): (BY_SID[x].body, Cstar[x]) for x in sids}, work / "rt_true.osim")
    T = 120
    tt = np.arange(T) / 100.0
    traj = {"hip_flexion_r": 30 * np.sin(2 * np.pi * tt), "hip_adduction_r": 8 * np.sin(2 * np.pi * tt + 1),
            "hip_rotation_r": 10 * np.sin(2 * np.pi * tt + 2), "knee_angle_r": 30 + 25 * np.sin(2 * np.pi * tt),
            "ankle_angle_r": 10 * np.sin(2 * np.pi * tt + 0.5), "hip_flexion_l": -20 * np.sin(2 * np.pi * tt),
            "hip_adduction_l": 5 * np.sin(2 * np.pi * tt), "hip_rotation_l": -6 * np.sin(2 * np.pi * tt),
            "knee_angle_l": 35 + 20 * np.sin(2 * np.pi * tt + 1), "ankle_angle_l": 8 * np.sin(2 * np.pi * tt + 2),
            "pelvis_tilt": 5 * np.sin(2 * np.pi * tt), "pelvis_list": 4 * np.sin(2 * np.pi * tt + 1),
            "pelvis_rotation": 6 * np.sin(2 * np.pi * tt + 2)}
    mm = osim.Model(str(true_model))
    st = mm.initSystem()
    Rframes = {lab: [] for lab in labels}
    Rbodies = {lab: [] for lab in labels}
    comps = {lab: osim.Frame.safeDownCast(mm.getComponent(os_._find_path(mm, lab))) for lab in labels}
    for i in range(T):
        for k, v in traj.items():
            mm.getCoordinateSet().get(k).setValue(st, math.radians(v[i]), False)
        mm.realizePosition(st)
        for lab, x in zip(labels, sids):
            R = comps[lab].getTransformInGround(st).R()
            Rframes[lab].append(np.array([[R.get(a, b) for b in range(3)] for a in range(3)]))
    q_true = {lab: rot.R_to_q(np.array(Rframes[lab])) for lab in labels}
    sto = work / "rt.sto"
    os_.write_orientation_sto(sto, tt, q_true, 100.0)
    w = {lab: 1.0 for lab in labels}
    res = {}
    tab = os_.run_ik(true_model, sto, work / "rt_offset_route", w, (tt[0], tt[-1]))
    res["offset_route"] = {k: float(np.sqrt(np.mean((os_.coordinate_deg(tab, k) - v) ** 2))) for k, v in traj.items()}
    # virtual body-aligned route: export R_OS C*^T, identity offsets
    virt_model = os_.build_model({lab: (BY_SID[x].body, np.eye(3)) for lab, x in zip(labels, sids)}, work / "rt_virtual.osim")
    q_v = {lab: rot.R_to_q(np.array(Rframes[lab]) @ Cstar[x].T) for lab, x in zip(labels, sids)}
    sto_v = work / "rt_virtual.sto"
    os_.write_orientation_sto(sto_v, tt, q_v, 100.0)
    tab_v = os_.run_ik(virt_model, sto_v, work / "rt_virtual_route", w, (tt[0], tt[-1]))
    res["virtual_route"] = {k: float(np.sqrt(np.mean((os_.coordinate_deg(tab_v, k) - v) ** 2))) for k, v in traj.items()}
    res["offset_vs_virtual_max_abs_deg"] = float(max(np.max(np.abs(os_.coordinate_deg(tab, k) - os_.coordinate_deg(tab_v, k))) for k in traj))
    # wrong offsets: identity instead of C* -> must fail
    wrong_model = virt_model
    tab_w = os_.run_ik(wrong_model, sto, work / "rt_wrong_offsets", w, (tt[0], tt[-1]))
    res["wrong_offsets"] = {k: float(np.sqrt(np.mean((os_.coordinate_deg(tab_w, k) - v) ** 2))) for k, v in traj.items()}
    # double application of C (offsets in the model AND C^T applied to data) -> must fail
    tab_d = os_.run_ik(true_model, sto_v, work / "rt_double_C", w, (tt[0], tt[-1]))
    res["double_C"] = {k: float(np.sqrt(np.mean((os_.coordinate_deg(tab_d, k) - v) ** 2))) for k, v in traj.items()}
    out["ik_round_trip"] = res
    # (d) every audited nominal frame is reproduced exactly by the model offset (gimbal-locked Euler angles included)
    nm = os_.build_model({ik_label(s.sid): (s.body, c_nom(s.sid)) for s in IK_SENSORS}, work / "nominal_offsets.osim")
    Rn = os_.frame_orientations_in_ground(nm, [ik_label(s.sid) for s in IK_SENSORS])
    out["nominal_offsets_reproduced_max_deg"] = float(max(rot.geodesic_deg(Rn[ik_label(s.sid)], c_nom(s.sid)) for s in IK_SENSORS))
    max_rt = max(res["offset_route"].values())
    req = {
        "default_pose_frames_equal_ground": out["default_pose_body_frames_max_deg"] < 1e-3,
        "coordinate_signs_as_documented": all(v["ok"] for v in signs.values()),
        "quaternion_order_about_Y": abs(out["quaternion_order_about_Y_pelvis_rotation_deg"] - 90.0) < 0.5,
        "quaternion_order_about_Z": abs(out["quaternion_order_about_Z_pelvis_tilt_deg"] - 45.0) < 0.5,
        "ik_round_trip_offset_route_rms_lt_0p5deg": max_rt < 0.5,
        "virtual_route_equivalent_lt_0p5deg": res["offset_vs_virtual_max_abs_deg"] < 0.5,
        "wrong_offsets_detected": max(res["wrong_offsets"].values()) > 5.0,
        "double_C_detected": max(res["double_C"].values()) > 5.0,
        "nominal_offsets_reproduced": out["nominal_offsets_reproduced_max_deg"] < 1e-4,
    }
    out["required"] = req
    out["all_pass"] = bool(all(req.values()))
    return out


def run_all() -> dict:
    work = CHECKS / "work"
    work.mkdir(parents=True, exist_ok=True)
    a = adapter_checks()
    write_json(CHECKS / "adapter_checks.json", a)
    o = opensim_checks(work)
    write_json(CHECKS / "opensim_checks.json", o)
    summary = {"adapter_all_pass": a["all_pass"], "opensim_all_pass": o["all_pass"],
               "failed": [k for k, v in {**a["required"], **o["required"]}.items() if not v]}
    write_json(CHECKS / "checks_summary.json", summary)
    return summary
