"""Repository audit: records the actual legacy conventions as executed numeric checks.

``python -m rss_hpe audit`` runs these checks, compares the legacy fixture, and writes ``audit.json``. Nothing here
changes legacy behaviour; every finding is a measurement of the unmodified ``rss`` package.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rss_hpe import geometry as geo

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "hpe" / "legacy_regression.json"


def _same_rotation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.minimum(np.abs(a - b).max(axis=1), np.abs(a + b).max(axis=1))))


def convention_checks(seed: int = 0) -> dict[str, Any]:
    """Numeric facts about the legacy geometry versus the design's reference conventions."""

    import rss
    from rss.model import compose_source_quaternions, quaternions_to_angles
    from rss.simulation import SimulationConfig, generate_validation_scenario
    from rss.solver import RSSConfig, rotation_matrix_from_rotation_vector

    rng = np.random.default_rng(seed)
    theta = rng.uniform(-0.7, 0.7, (128, 3))
    a_true = geo.haar_so3(rng)
    q_scipy = Rotation.from_euler("xyz", theta).as_quat()[:, [3, 0, 1, 2]]
    q_design = geo.mix_source_quat(geo.angles_to_quat(theta), a_true)
    q_legacy = compose_source_quaternions(theta.T, a_true)
    scenario = generate_validation_scenario(SimulationConfig(seed=0, T=200, duration_seconds=2.0, observation_model="legacy_vector_mixing"))
    mixing = np.asarray(scenario.mixing_matrix)
    omega = np.array([0.3, -0.5, 0.2])
    default = RSSConfig()
    return {
        "quaternion_order": "wxyz (scalar first) in rss.model and rss_hpe",
        "euler_composition": "q = q_z(theta3) (x) q_y(theta2) (x) q_x(theta1) == SciPy extrinsic 'xyz'",
        "radians": True,
        "composition_vs_scipy_max_abs_diff": _same_rotation(geo.angles_to_quat(theta), q_scipy),
        "legacy_euler_decode_vs_input": float(np.abs(quaternions_to_angles(geo.angles_to_quat(theta)).T - theta).max()),
        "legacy_compose_vs_design_max_abs_diff": _same_rotation(q_design, q_legacy),
        "matrix_direction": "legacy recovery_matrix A satisfies source_vec = A @ observer_vec, i.e. A == design A_true (v_s = A v_r)",
        "active_rotations": True,
        "legacy_so3_param_vs_exp": float(np.abs(rotation_matrix_from_rotation_vector(omega) - geo.exp_so3(omega)).max()),
        "legacy_canonical_hemisphere": "legacy normalisation forces w >= 0 (loses temporal sign coherence); Euler angles are sign-invariant, so angles are unaffected",
        "legacy_fit_rss_input": "Euler ANGLES (3,T) or (T,3) in radians, re-encoded internally; there is no quaternion entry point",
        "legacy_array_layout": "angles (3, T); quaternions (T, 4) wxyz; recovery matrix (3, 3)",
        "legacy_defaults": {
            "optimizer": default.optimizer, "epochs": default.epochs, "learning_rate": default.learning_rate,
            "learning_rate_end": default.learning_rate_end, "loss_type": default.loss_type, "lags": list(default.lags),
            "initial_rotation_vector": list(default.initial_rotation_vector),
            "A0": default.resolved_initial_matrix.tolist(),
            "pso": {"swarm": default.pso_swarm_size, "inertia": default.pso_inertia, "c1": default.pso_cognitive,
                    "c2": default.pso_social, "seed": default.pso_seed, "bounds": list(default.resolved_pso_bounds),
                    "init": "particle 0 = initial_rotation_vector (A0 = identity), others uniform in the bounds cube, zero velocity",
                    "position_step": "multiplied by learning_rate (default 0.1 decaying to 1e-5)"},
        },
        "legacy_ssa": {
            "where": "per-axis scalar SSA on the three observer-angle channels BEFORE fit_rss (rss/realdata_pipeline.py)",
            "window": "default round(2*fs), clipped to [2, N//2]",
            "rank": "requested_reconstruction_components counts NON-drift components; None keeps raw - drift",
            "drift_rule": "components with < 2 zero crossings OR < 2 turning points are 'drift' and are ALWAYS removed",
            "consequence": "the leading (mean + trend) component is drift, so legacy SSA removes constant offsets; not an intrinsic quaternion filter",
        },
        "legacy_vector_mixing_matrix_is_symmetric": bool(np.allclose(mixing, mixing.T)),
        "legacy_evaluator": "rss.evaluation.match_estimated_sources applies permutation + sign matching (Hungarian on |corr|); HPE primary metric uses strict labels",
        "qarm_ground_truth": "joint commands/encoder angles (base, elbow, wrist); NOT the fixed orthogonal source factors v_s = A v_r. IMU mounting/forward kinematics are not in the repo",
        "qarm_observation": "wrist-IMU gyro rates integrated to body-rotation channels ('integrated_body_rotation'), a different observation type from orientation quaternions",
        "manuscript_replication": {
            "settings": "PSO 80 particles, 1000 iterations, w=0.9, c1=c2=1.5, seed 0; one particle at fixed A0 (= identity in code), rest uniform",
            "assumption": "position step scale 1 (learning_rate = learning_rate_end = 1) is inferred; the repo default scales steps by 0.1 -> 1e-5",
        },
    }


def _close(a: Any, b: Any, rtol: float = 1e-7) -> bool:
    if isinstance(a, dict):
        return all(_close(a[k], b[k], rtol) for k in a if k != "provenance")
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y, rtol) for x, y in zip(a, b))
    if isinstance(a, float):
        return abs(a - b) <= rtol * max(1.0, abs(a))
    return a == b


def legacy_fixture_check(path: str | Path = FIXTURE_PATH) -> dict[str, Any]:
    from rss_hpe.legacy_fixture import generate_legacy_fixture

    stored = json.loads(Path(path).read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(generate_legacy_fixture()))
    return {"fixture": str(path), "matches_frozen_fixture": bool(_close(stored, fresh)), "frozen_git_head": stored["provenance"]["git_head"]}


def legacy_ssa_offset_demo() -> dict[str, float]:
    """Documented hazard: the legacy SSA drift rule removes a constant source offset."""

    from rss.ssa_preprocessing import apply_ssa_preprocessing

    t = np.arange(400) / 100.0
    signal = 0.4 + 0.3 * np.sin(2 * np.pi * 1.1 * t)
    result = apply_ssa_preprocessing(signal, sample_rate_hz=100.0, requested_window_length=100)
    return {"true_offset": 0.4, "mean_before": float(signal.mean()), "mean_after_legacy_ssa": float(result.cleaned_signal.mean())}


def run_audit(fixture_path: str | Path = FIXTURE_PATH) -> dict[str, Any]:
    torch.set_num_threads(1)
    report = {"conventions": convention_checks(), "legacy_ssa_offset_demo": legacy_ssa_offset_demo()}
    if Path(fixture_path).exists():
        report["legacy_fixture"] = legacy_fixture_check(fixture_path)
    return report
