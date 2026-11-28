"""Source-to-anatomy assignment P = R_BU (protocol page 8), frozen deterministic rules.

Candidates: the 24 proper signed permutations P (det +1).  Correction relative to nominal: R = P A (rotation
from nominal-body to corrected-body coordinates); geodesic size theta(P) = angle(P A).

Admissibility (mounting direction / nominal orientation prior): theta(P) <= admissible_max_deg.
PRIMARY rule 'amplitude' (the scan's DOF/amplitude idea as a declared heuristic):
  femur / tibia / calcn (one dominant free DOF in the model: flexion about body +Z):
    k* = source with the largest median per-cycle robust amplitude (P95 - P5 of the recovered source angle) on
    the calibration cycles; only admissible candidates that send source k* to the body Z axis are kept; among
    them the smallest theta wins (signs therefore follow the nominal mounting directions, never the optical data).
  pelvis (no prespecified dominant DOF): nominal-geometry rule.
  If no admissible candidate satisfies the amplitude constraint -> nominal-geometry candidate, flagged.
SENSITIVITY rule 'nominal': argmin theta over all 24 candidates.
Ties (|delta theta| < 1e-9 deg) -> first in the fixed candidate order of rot.proper_signed_permutations().
"""

from __future__ import annotations

import numpy as np

from . import rot

DOMINANT_FLEXION_BODIES = ("femur_l", "femur_r", "tibia_l", "tibia_r", "calcn_l", "calcn_r")


def cycle_amplitudes(source_angles: np.ndarray, cycles: list[tuple[int, int]]) -> np.ndarray:
    """(n_cycles, 3) robust amplitude P95 - P5 (deg) of each recovered source angle within each cycle."""

    out = []
    for a, b in cycles:
        seg = np.degrees(source_angles[:, a:b + 1])
        out.append(np.percentile(seg, 95, axis=1) - np.percentile(seg, 5, axis=1))
    return np.asarray(out)


def choose(A: np.ndarray, body: str, amplitudes: np.ndarray | None, rule: str, admissible_max_deg: float) -> dict:
    perms = rot.proper_signed_permutations()
    theta = np.array([float(rot.geodesic_deg(P @ A)) for P in perms])
    nominal_idx = int(np.argmin(theta))
    info = {"rule": rule, "theta_all_deg": theta.tolist(), "nominal_index": nominal_idx, "flag": ""}
    amp_med = None
    stability = None
    if amplitudes is not None and len(amplitudes):
        amp_med = np.median(amplitudes, axis=0)
        top = np.argmax(amplitudes, axis=1)
        k_star = int(np.argmax(amp_med))
        stability = float(np.mean(top == k_star))
        info.update({"amplitude_median_deg": amp_med.tolist(), "dominant_source": k_star,
                     "dominant_rank_stability": stability, "n_cycles": int(len(amplitudes))})
    if rule == "nominal" or body not in DOMINANT_FLEXION_BODIES or amp_med is None:
        idx = nominal_idx
        if rule == "amplitude" and body not in DOMINANT_FLEXION_BODIES:
            info["flag"] = "no_dominant_dof_prespecified->nominal_rule"
        if rule == "amplitude" and amp_med is None and body in DOMINANT_FLEXION_BODIES:
            info["flag"] = "no_calibration_cycles->nominal_rule"
    else:
        k_star = info["dominant_source"]
        # P maps source coords to body coords: P[:, k] is the body axis of source k.  Body Z = index 2.
        ok = [i for i, P in enumerate(perms) if abs(P[2, k_star]) == 1.0 and theta[i] <= admissible_max_deg]
        if ok:
            idx = min(ok, key=lambda i: (round(theta[i], 9), i))
        else:
            idx = nominal_idx
            info["flag"] = "amplitude_rule_unsatisfiable_within_admissible->nominal_rule"
    info.update({"index": idx, "P": perms[idx].tolist(), "theta_deg": float(theta[idx]),
                 "admissible": bool(theta[idx] <= admissible_max_deg)})
    n_tied = int(np.sum(np.abs(theta - theta[idx]) < 1e-9))
    info["n_tied"] = n_tied
    return info
