"""Processed RSS modes -> anatomical axes (amplitude rule) -> GT-based sign fix and offsets.

Outputs (processed/):
  bout_index.csv        evaluation/calibration bout -> processed limb_angle_mode.csv
  assignment.csv        per bout x body: mode amplitudes, assigned axis of each file mode
  signs.csv             per bout x body x axis: sigma (+1/-1), how it was chosen
  offsets.csv           per bout x coordinate: direct-method offset c (deg)
  segment_angles/<bout>.npz   per body (T,3) sign-fixed anatomical angles [X, Y, Z] (rad) and the composition order
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .paths import NEWDATA, ORIG_MANIFESTS, PROCESSED, activate, config, orig_config

activate()
from rgv.evaluate import normalise  # noqa: E402
from rgv.reference import template  # noqa: E402

AX = {"X": 0, "Y": 1, "Z": 2}
BODIES = ["pelvis", "femur_l", "tibia_l", "calcn_l", "femur_r", "tibia_r", "calcn_r"]
COORDS = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]
# planar joint model: coordinate -> [(body template, axis, coefficient)], side factor for hip add/rot on the left
JOINT_MODEL = {
    "hip_flexion": [("femur_{s}", 2, 1.0), ("pelvis", 2, -1.0)],
    "hip_adduction": [("femur_{s}", 0, 1.0), ("pelvis", 0, -1.0)],
    "hip_rotation": [("femur_{s}", 1, 1.0), ("pelvis", 1, -1.0)],
    "knee_angle": [("femur_{s}", 2, 1.0), ("tibia_{s}", 2, -1.0)],
    "ankle_angle": [("calcn_{s}", 2, 1.0), ("tibia_{s}", 2, -1.0)],
}
SIDE_FACTOR = {("hip_adduction", "l"): -1.0, ("hip_rotation", "l"): -1.0}
# sign bits searched against the template (the others follow the chain rule)
FIT_BITS = [("pelvis", 0), ("pelvis", 1), ("pelvis", 2)] + [
    (f"{b}_{s}", a) for s in ("l", "r") for b, a in (("femur", 0), ("femur", 1), ("femur", 2), ("tibia", 2), ("calcn", 2))]
CHAIN_BITS = [(f"{b}_{s}", a, f"{p}_{s}") for s in ("l", "r") for b, p in (("tibia", "femur"), ("calcn", "tibia")) for a in (0, 1)]


def body_class(body: str) -> str:
    return body.split("_")[0]


def bout_index() -> pd.DataFrame:
    """All non-excluded bouts of the original split, matched to the processed files by recording timestamp + phase."""

    s = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    s = s[s.role != "excluded"].copy()
    m = pd.read_csv(NEWDATA / "manifest.csv")
    m["ts"] = m.recording.str.extract(r"^\s*(\d+)")[0]
    s["ts"] = s.path.str.extract(r"/(\d{10})\s*_")[0]
    rows = []
    for _, r in s.iterrows():
        h = m[(m.ts == r.ts) & (m.phase == r.phase)]
        rows.append({"bout_id": r.bout_id, "session_id": r.session_id, "participant": r.participant, "trial": r.trial,
                     "phase": r.phase, "role": r.role, "n_rows": int(r.n_rows),
                     "rss_file": None if h.empty else h.file.iloc[0],
                     "rss_n_samples": None if h.empty else int(h.n_samples.iloc[0]),
                     "rss_missing_segments": None if h.empty else h.missing_segments.iloc[0]})
    d = pd.DataFrame(rows)
    d["has_rss"] = d.rss_file.notna() & (d.rss_n_samples == d.n_rows)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    d.to_csv(PROCESSED / "bout_index.csv", index=False)
    return d


def load_modes(rss_file: str) -> dict[str, np.ndarray]:
    """body -> (T,3) file modes 1..3 (rad)."""

    src = config()["rss_data"]["body_sources"]
    d = pd.read_csv(NEWDATA / rss_file)
    out = {}
    for body, limb in src.items():
        cols = [f"{limb}_mode_{k}" for k in (1, 2, 3)]
        if all(c in d for c in cols):
            out[body] = d[cols].to_numpy(float)
    return out


def _cycles(bout_id: str) -> dict[str, list[tuple[int, int]]]:
    ev = pd.read_csv(ORIG_MANIFESTS / "gait_events.csv")
    ev = ev[(ev.bout_id == bout_id) & ev.accepted]
    return {s: [(int(a), int(b)) for a, b in zip(ev[ev.side == s].hs_start, ev[ev.side == s].hs_end)] for s in ("l", "r")}


def _amplitudes(X: np.ndarray, cyc: list[tuple[int, int]]) -> np.ndarray:
    Xd = np.degrees(X)
    if not cyc:
        return np.percentile(Xd, 95, axis=0) - np.percentile(Xd, 5, axis=0)
    a = [np.percentile(Xd[i:j + 1], 95, axis=0) - np.percentile(Xd[i:j + 1], 5, axis=0) for i, j in cyc]
    return np.median(np.asarray(a), axis=0)


def assign(modes: dict[str, np.ndarray], cyc: dict) -> dict[str, dict]:
    """body -> {'axes': body axis index of file mode 1..3, 'amp': amplitudes, 'rank': amplitude rank of each mode}."""

    order = config()["assignment"]["axis_order_by_amplitude"]
    out = {}
    for body, X in modes.items():
        c = cyc["l"] + cyc["r"] if body == "pelvis" else cyc[body[-1]]
        amp = _amplitudes(X, c)
        rank = np.argsort(np.argsort(-amp))               # 0 = largest
        axes = [AX[order[body_class(body)][int(k)]] for k in rank]
        out[body] = {"axes": axes, "amp": amp, "rank": rank}
    return out


def anatomical(modes: dict, asg: dict) -> dict[str, np.ndarray]:
    """body -> (T,3) angle about body X, Y, Z (rad), before the sign fix."""

    out = {}
    for body, X in modes.items():
        A = np.zeros_like(X)
        for k, a in enumerate(asg[body]["axes"]):
            A[:, a] = X[:, k]
        out[body] = A
    return out


def _cycle_mean(y: np.ndarray, cyc: list[tuple[int, int]], n: int) -> np.ndarray | None:
    C = [normalise(None, y, a, b, n) for a, b in cyc]
    C = [c for c in C if np.all(np.isfinite(c))]
    return np.mean(C, axis=0) if C else None


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / d) if d > 0 else 0.0


def fit_signs(ang: dict[str, np.ndarray], cyc: dict, ref: pd.DataFrame, n: int) -> tuple[dict, dict, pd.DataFrame]:
    """Exhaustive search of the FIT_BITS signs maximising the summed template correlation of the planar joint angles.
    Returns sigma[(body, axis)], per-coordinate cycle-mean curves (with sigma, before offset), and a per-coordinate table."""

    curves = {}   # (body, axis, side) -> cycle-mean (deg) over that side's cycles
    for s in ("l", "r"):
        for body, A in ang.items():
            if body != "pelvis" and not body.endswith("_" + s):
                continue
            for a in range(3):
                m = _cycle_mean(np.degrees(A[:, a]), cyc[s], n)
                if m is not None:
                    curves[(body, a, s)] = m
    bits = [b for b in FIT_BITS if b[0] in ang]
    terms = []    # (coord_side, [(bit index, coef*side_factor, curve)], template)
    for s in ("l", "r"):
        for c in COORDS:
            parts = []
            for bt, a, coef in JOINT_MODEL[c]:
                body = bt.format(s=s)
                if body not in ang:
                    continue
                if (body, a, s) not in curves:
                    parts = []
                    break
                parts.append((bits.index((body, a)), coef * SIDE_FACTOR.get((c, s), 1.0), curves[(body, a, s)]))
            dist = JOINT_MODEL[c][0][0].format(s=s)
            if not parts or dist not in ang:
                continue
            g, _ = template(ref, f"{c}_{s}")
            terms.append((f"{c}_{s}", parts, g))
    best, best_v = None, -np.inf
    S = np.array(list(itertools.product((1.0, -1.0), repeat=len(bits))))
    total = np.zeros(len(S))
    for _, parts, g in terms:
        # every combination of the (at most 2) bits involved -> correlation
        idx = [p[0] for p in parts]
        sub = S[:, idx]
        uniq, inv = np.unique(sub, axis=0, return_inverse=True)
        vals = np.array([_corr(sum(u[k] * parts[k][1] * parts[k][2] for k in range(len(parts))), g) for u in uniq])
        total += vals[inv.ravel()]
    i = int(np.argmax(total))   # ties -> first in product order (all +1 first)
    best, best_v = S[i], float(total[i])
    sigma = {bits[k]: float(best[k]) for k in range(len(bits))}
    rows, coord_curves = [], {}
    for name, parts, g in terms:
        y = sum(sigma[bits[p[0]]] * p[1] * p[2] for p in parts)
        y0 = sum(p[1] * p[2] for p in parts)
        coord_curves[name] = y
        rows.append({"coordinate": name, "r_fixed": _corr(y, g), "r_as_stored": _corr(y0, g),
                     "offset_deg": float(g.mean() - y.mean())})
    return sigma, coord_curves, pd.DataFrame(rows).assign(objective=best_v)


def chain_signs(ang: dict, sigma: dict) -> dict:
    out = dict(sigma)
    for body, a, prox in CHAIN_BITS:
        if body not in ang:
            continue
        if prox not in ang:
            out[(body, a)] = 1.0
            continue
        sp = out.get((prox, a), 1.0)
        out[(body, a)] = 1.0 if _corr(ang[body][:, a], sp * ang[prox][:, a]) >= 0 else -1.0
    for body in ang:
        for a in range(3):
            out.setdefault((body, a), 1.0)
    return out


def build() -> dict:
    """Assignment + sign fix + offsets for every bout with a processed RSS file (evaluation and calibration)."""

    idx = bout_index()
    ref = pd.read_csv(ORIG_MANIFESTS / "reference_template.csv")
    n = int(orig_config()["evaluation"]["phase_points"])
    A_rows, S_rows, O_rows = [], [], []
    seg_dir = PROCESSED / "segment_angles"
    seg_dir.mkdir(parents=True, exist_ok=True)
    for _, b in idx[idx.has_rss].iterrows():
        modes = load_modes(b.rss_file)
        cyc = _cycles(b.bout_id)
        asg = assign(modes, cyc)
        ang = anatomical(modes, asg)
        sigma, _, ctab = fit_signs(ang, cyc, ref, n)
        sig = chain_signs(ang, sigma)
        for body, info in asg.items():
            A_rows.append({"bout_id": b.bout_id, "participant": b.participant, "role": b.role, "body": body,
                           **{f"amp_mode{k + 1}_deg": float(info["amp"][k]) for k in range(3)},
                           **{f"axis_mode{k + 1}": "XYZ"[info["axes"][k]] for k in range(3)},
                           "file_order_is_amplitude_order": bool(list(info["rank"]) == [0, 1, 2])})
            for a in range(3):
                how = "template" if (body, a) in sigma else ("chain" if any(cb[0] == body and cb[1] == a for cb in CHAIN_BITS) else "default")
                S_rows.append({"bout_id": b.bout_id, "participant": b.participant, "session_id": b.session_id, "role": b.role,
                               "body": body, "axis": "XYZ"[a], "sigma": sig[(body, a)], "how": how})
        for r in ctab.itertuples():
            O_rows.append({"bout_id": b.bout_id, "participant": b.participant, "role": b.role, "coordinate": r.coordinate,
                           "offset_deg": r.offset_deg, "r_cyclemean_fixed": r.r_fixed, "r_cyclemean_as_stored": r.r_as_stored,
                           "objective": r.objective})
        fixed = {body: A * np.array([sig[(body, a)] for a in range(3)]) for body, A in ang.items()}
        np.savez(seg_dir / f"{b.bout_id}.npz", **{f"{body}__angles": v for body, v in fixed.items()},
                 **{f"{body}__axes": np.array(asg[body]["axes"]) for body in fixed})
    pd.DataFrame(A_rows).to_csv(PROCESSED / "assignment.csv", index=False)
    pd.DataFrame(S_rows).to_csv(PROCESSED / "signs.csv", index=False)
    pd.DataFrame(O_rows).to_csv(PROCESSED / "offsets.csv", index=False)
    return {"bouts_with_rss": int(idx.has_rss.sum()), "bouts_without_rss": idx[~idx.has_rss].bout_id.tolist()}


def load_segment_angles(bout_id: str) -> tuple[dict, dict]:
    z = np.load(PROCESSED / "segment_angles" / f"{bout_id}.npz")
    ang = {k.split("__")[0]: z[k] for k in z.files if k.endswith("__angles")}
    axes = {k.split("__")[0]: [int(x) for x in z[k]] for k in z.files if k.endswith("__axes")}
    return ang, axes
