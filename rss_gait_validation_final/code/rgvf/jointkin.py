"""Direct joint angles (no IK solver) from segment orientations, using the generic Rajagopal2015 model's OWN joint
definitions so that the coordinates are the same quantities OpenSense reports.

For a proximal body P and distal body D with ground orientations R_GP(t), R_GD(t), the measured relative rotation is
    M(t) = R_GP(t)^T R_GD(t).
  hip   (pelvis -> femur, CustomJoint, identity joint frames): M = Rot(e1,q1) Rot(e2,q2) Rot(e3,q3) with signed unit
        axes e_i probed from the model; exact closed-form (body-fixed Euler) decomposition.
  knee  (femur -> tibia, walker_knee: knee_angle + spline-coupled rotations) and
  ankle (tibia -> talus PinJoint, calcn welded to talus): one coordinate q; the model path R(q) is tabulated with
        OpenSim (0.05 deg grid) and q(t) = argmax_q tr(R(q)^T M(t)) (= minimum geodesic distance), refined by a
        parabola through the three best grid points.  The off-path residual angle is kept as a diagnostic.
No coordinate clamps are applied.  Every definition is checked against the model's forward kinematics (verify()).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .paths import DIAG, PROCESSED, activate, config, write_json

activate()
from rgv.opensense import _osim  # noqa: E402
from rgv.paths import MODEL_GENERIC  # noqa: E402

TABLES = PROCESSED / "joint_tables.npz"
JOINTS = {  # joint -> (proximal body template, distal body template, coordinates)
    "hip": ("pelvis", "femur_{s}", ["hip_flexion_{s}", "hip_adduction_{s}", "hip_rotation_{s}"]),
    "knee": ("femur_{s}", "tibia_{s}", ["knee_angle_{s}"]),
    "ankle": ("tibia_{s}", "calcn_{s}", ["ankle_angle_{s}"]),
}
BASIS = "XYZ"


def _R(rm) -> np.ndarray:
    return np.array([[rm.get(i, k) for k in range(3)] for i in range(3)])


class _Model:
    def __init__(self):
        osim = _osim()
        self.m = osim.Model(str(MODEL_GENERIC))
        self.s = self.m.initSystem()
        self.cs = self.m.getCoordinateSet()

    def rel(self, coords: dict[str, float], prox: str, dist: str) -> np.ndarray:
        for i in range(self.cs.getSize()):
            c = self.cs.get(i)
            c.setValue(self.s, float(coords.get(c.getName(), 0.0)), False)
        self.m.realizePosition(self.s)
        bs = self.m.getBodySet()
        Rp = _R(bs.get(prox).getTransformInGround(self.s).R())
        Rd = _R(bs.get(dist).getTransformInGround(self.s).R())
        return Rp.T @ Rd


def build_tables() -> dict:
    cfg = config()["direct"]["grid_deg"]
    M = _Model()
    out, meta = {}, {"model": str(MODEL_GENERIC), "hip_axes": {}}
    for s in ("r", "l"):
        # hip: probe signed axes from the model (small single-coordinate rotations)
        prox, dist, coords = (x.format(s=s) if isinstance(x, str) else [c.format(s=s) for c in x] for x in JOINTS["hip"])
        R0 = M.rel({}, prox, dist)
        seq, sign = "", []
        for c in coords:
            d = 1e-3
            rv = Rotation.from_matrix(R0.T @ M.rel({c: d}, prox, dist)).as_rotvec() / d
            k = int(np.argmax(np.abs(rv)))
            if abs(abs(rv[k]) - 1) > 1e-6 or np.linalg.norm(rv) - abs(rv[k]) > 1e-6:
                raise ValueError(f"{c}: hip axis is not a signed basis vector: {rv}")
            seq += BASIS[k]
            sign.append(float(np.sign(rv[k])))
        meta["hip_axes"][s] = {"sequence": seq, "signs": sign, "R0_identity_dev": float(np.abs(R0 - np.eye(3)).max())}
        out[f"hip_R0_{s}"] = R0
        for j in ("knee", "ankle"):
            prox, dist = JOINTS[j][0].format(s=s), JOINTS[j][1].format(s=s)
            c = JOINTS[j][2][0].format(s=s)
            lo, hi = cfg[j]
            g = np.arange(lo, hi + 1e-9, 0.05)
            out[f"{j}_grid_{s}"] = g
            out[f"{j}_R_{s}"] = np.stack([M.rel({c: np.radians(v)}, prox, dist) for v in g])
    np.savez_compressed(TABLES, **out)
    write_json(PROCESSED / "joint_tables_meta.json", meta)
    return meta


_TAB = None


def tables():
    global _TAB
    if _TAB is None:
        with np.load(TABLES) as z:
            _TAB = {k: z[k] for k in z.files}
        from .paths import read_json

        _TAB["meta"] = read_json(PROCESSED / "joint_tables_meta.json")
    return _TAB


def hip_angles(M: np.ndarray, side: str) -> np.ndarray:
    """(T,3,3) pelvis->femur relative rotations -> (T,3) [flexion, adduction, rotation] in degrees."""

    t = tables()
    ax = t["meta"]["hip_axes"][side]
    Mc = np.einsum("ji,tjk->tik", t[f"hip_R0_{side}"], M)
    eul = Rotation.from_matrix(Mc).as_euler(ax["sequence"].upper(), degrees=True)  # uppercase = intrinsic (body-fixed)
    return eul * np.asarray(ax["signs"])[None, :]


def path_angle(M: np.ndarray, joint: str, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(T,3,3) -> q (deg), off-path residual (deg), at-grid-edge flag."""

    t = tables()
    g, Rg = t[f"{joint}_grid_{side}"], t[f"{joint}_R_{side}"]
    S = M.reshape(len(M), 9) @ Rg.reshape(len(Rg), 9).T          # tr(R(q)^T M)
    k = np.argmax(S, axis=1)
    edge = (k == 0) | (k == len(g) - 1)
    kk = np.clip(k, 1, len(g) - 2)
    i = np.arange(len(M))
    y0, y1, y2 = S[i, kk - 1], S[i, kk], S[i, kk + 1]
    den = y0 - 2 * y1 + y2
    off = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / den, 0.0)
    off = np.clip(off, -1, 1)
    q = g[kk] + off * (g[1] - g[0])
    smax = np.clip(S[i, k], -1, 3)
    resid = np.degrees(np.arccos(np.clip((smax - 1) / 2, -1, 1)))
    return q, resid, edge


def verify(n: int = 200, seed: int = 0) -> dict:
    """Forward-kinematics identity checks: random coordinates -> model relative rotation -> recovered coordinates."""

    rng = np.random.default_rng(seed)
    M = _Model()
    res = {}
    for s in ("r", "l"):
        prox, dist = "pelvis", f"femur_{s}"
        cs = [c.format(s=s) for c in JOINTS["hip"][2]]
        Q = np.column_stack([rng.uniform(-60, 90, n), rng.uniform(-30, 30, n), rng.uniform(-40, 40, n)])
        Ms = np.stack([M.rel(dict(zip(cs, np.radians(q))), prox, dist) for q in Q])
        res[f"hip_{s}_max_err_deg"] = float(np.abs(hip_angles(Ms, s) - Q).max())
        for j, (lo, hi) in (("knee", (-10, 140)), ("ankle", (-50, 40))):
            prox, dist = JOINTS[j][0].format(s=s), JOINTS[j][1].format(s=s)
            c = JOINTS[j][2][0].format(s=s)
            q = rng.uniform(lo, hi, n)
            Ms = np.stack([M.rel({c: np.radians(v)}, prox, dist) for v in q])
            qh, r, e = path_angle(Ms, j, s)
            res[f"{j}_{s}_max_err_deg"] = float(np.abs(qh - q).max())
            res[f"{j}_{s}_max_residual_deg"] = float(r.max())
    res["all_below_0.01deg"] = bool(all(v < 0.01 for k, v in res.items() if k.endswith("err_deg")))
    write_json(DIAG / "direct_joint_definition_checks.json", res)
    return res
