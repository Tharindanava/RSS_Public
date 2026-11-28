"""Revised branches: per-sensor mountings, orientation tables (heading convention), OpenSim models, IK, freeze.

Heading conventions (attitude.py):
  H1 'inherited'  C_ref = C_nom for every sensor (as original P3): body heading at t0 = heading of T(C_nom,u) R^T
  H0 'mount-consistent zero heading'  C_ref = C_model (as original P2 / P3h): every body has zero twist about
     vertical at t0 -- the SAME pose assumption as the P2 baseline; relative segment headings remain unobserved.
The original P2, P3, P3h, P3n IK outputs are reused read-only from rss_gait_validation/results/ik.
"""

from __future__ import annotations

import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import cache
from .attitude import table
from .paths import (CONFIGS, DIAG, MANIFESTS, ORIG_MANIFESTS, ORIG_RESULTS, PROCESSED, RESULTS, activate, code_hash,
                    config, read_json, sha256_file, write_json)

activate()
from rgv import rot  # noqa: E402
from rgv.register import BY_SID, body_weights, c_nom, ik_label  # noqa: E402

ORIGINAL_BRANCHES = ["P2", "P3", "P3h", "P3n"]


def _branches() -> dict:
    return config()["branches"]


BRANCHES = list(ORIGINAL_BRANCHES) + list(read_json(CONFIGS / "revision_config.json")["branches"])

ALT_STANDARD_SIGN = {  # convention sensitivity: frames implied by the STANDARD accelerometer sign
    "limb_l": np.diag([-1.0, -1.0, 1.0]), "limb_r": np.diag([-1.0, -1.0, 1.0]),
    "torso": np.diag([-1.0, -1.0, 1.0]),          # = the drawing (x down, y right, z back)
    "foot_l": np.diag([1.0, -1.0, -1.0]), "foot_r": np.diag([1.0, -1.0, -1.0]),   # owner verbal: z down, x to leg
}


def mot_path(bout_id: str, branch: str) -> Path | None:
    root = (ORIG_RESULTS if branch in ORIGINAL_BRANCHES else RESULTS) / "ik" / bout_id / branch
    mots = [p for p in sorted(root.glob("*.mot")) if "orientationErrors" not in p.name]
    return mots[-1] if mots else None


def session_mountings(sess: str) -> dict[str, dict[str, np.ndarray]]:
    from .diagnostics import mountings

    return mountings(sess)


def branch_mounting(spec: dict, sid: str, M: dict) -> np.ndarray:
    body = BY_SID[sid].body
    kind = body.split("_")[0]
    src = spec["mounting"].get(kind, spec["mounting"].get("default", "NOM"))
    if src == "ALT_STANDARD_SIGN":
        return c_nom(sid) @ ALT_STANDARD_SIGN[BY_SID[sid].sclass]
    if src in M and sid in M[src]:
        return M[src][sid]
    if src != "NOM":
        FALLBACKS.append({"sid": sid, "requested": src, "used": "NOM"})
    return c_nom(sid)


FALLBACKS: list = []


def build_and_ik(workers: int = 40) -> dict:
    cfg = config()
    specs = cfg["branches"]
    split = pd.read_csv(ORIG_MANIFESTS / "split_manifest.csv")
    jobs, mats_out = [], {}
    for _, b in split[split.role == "evaluation"].iterrows():
        sids = cache.bout_sensors(b)
        M = session_mountings(b.session_id)
        T = None
        w = {ik_label(s): wt for s, wt in body_weights(sids).items()}
        for br, spec in specs.items():
            od = RESULTS / "ik" / b.bout_id / br
            mdl = PROCESSED / b.session_id / "models" / f"model_{br}.osim"
            offs, tabs = {}, {}
            for sid in sids:
                Cm = branch_mounting(spec, sid, M)
                ok, orth, det = rot.is_proper_rotation(Cm, 1e-6)
                if not ok:
                    raise ValueError(f"{br} {sid}: improper mounting (det {det})")
                d = cache.load(b.bout_id, sid)
                up = d["up_ssa"] * (-1.0 if spec.get("accel_sign") == "standard" else 1.0)
                Cref = Cm if spec["heading"] == "H0" else c_nom(sid)
                tabs[ik_label(sid)] = table(d["q_ssa"], up, Cref)
                offs[ik_label(sid)] = (BY_SID[sid].body, Cm)
                mats_out.setdefault(b.session_id, {}).setdefault(br, {})[sid] = Cm.tolist()
                T = len(d["q_ssa"])
            if not mdl.exists():
                from rgv.opensense import build_model

                build_model(offs, mdl)
            sto = PROCESSED / b.session_id / b.bout_id / f"orientations_{br}.sto"
            if not sto.exists():
                from rgv.opensense import write_orientation_sto

                write_orientation_sto(sto, np.arange(T) / 100.0, tabs, 100.0)
            if any(od.glob("*.mot")):
                continue
            jobs.append((b.bout_id, br, str(mdl), str(sto), w, float((T - 1) / 100.0), str(od), float(cfg["ik"]["accuracy"])))
        write_json(PROCESSED / b.session_id / b.bout_id / "ik_sensor_set.json", {"sensors": sids, "weights": w})
    write_json(RESULTS / "revised_mountings.json", {"convention": "C = R_BS (columns: sensor axes in body coords), OpenSim body frame",
                                                    "fallbacks_to_nominal": FALLBACKS, "sessions": mats_out})
    rt, failed = [], []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_ik_job, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                rt.append(f.result())
            except Exception:
                failed.append((futs[f][:2], traceback.format_exc()[-300:]))
    if rt:
        pd.DataFrame(rt).to_csv(RESULTS / "ik_runtimes.csv", index=False)
    return {"jobs": len(jobs), "done": len(rt), "failed": failed}


def _ik_job(args):
    bout_id, br, model, sto, w, t_end, od, acc = args
    activate()
    from rgv.opensense import run_ik

    t0 = time.perf_counter()
    tab = run_ik(Path(model), Path(sto), Path(od), w, (0.0, t_end), acc)
    return {"bout_id": bout_id, "branch": br, "runtime_s": time.perf_counter() - t0, "mot": tab["mot_path"]}


def ik(workers: int = 40) -> dict:
    return build_and_ik(workers)


# ------------------------------------------------------------------------------------------------- freeze
def freeze_hashes() -> dict:
    return {"revision_config_sha256": sha256_file(CONFIGS / "revision_config.json"), "revision_code_sha256": code_hash(),
            "functional_matrices_sha256": sha256_file(PROCESSED / "functional_matrices.json"),
            "restart_reanalysis_sha256": sha256_file(DIAG / "restart_reanalysis.csv"),
            "original_freeze_manifest_sha256": sha256_file(ORIG_MANIFESTS / "freeze_manifest.json"),
            "original_rss_matrices_sha256": sha256_file(ORIG_RESULTS / "rss_matrices.json"),
            "original_split_sha256": sha256_file(ORIG_MANIFESTS / "split_manifest.csv"),
            "original_events_sha256": sha256_file(ORIG_MANIFESTS / "gait_events.csv"),
            "reference_template_sha256": sha256_file(ORIG_MANIFESTS / "reference_template.csv")}


def freeze(note: str = "") -> dict:
    f = MANIFESTS / "revision_freeze_manifest.json"
    if f.exists() and not note:
        raise SystemExit("re-freezing requires --note")
    if f.exists():
        hist = MANIFESTS / "freeze_history"
        hist.mkdir(exist_ok=True)
        old = read_json(f)
        write_json(hist / f"revision_freeze_{old['time'].replace(':', '')}.json", old)
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note or "initial revision freeze before template scoring",
           "hashes": freeze_hashes()}
    write_json(f, out)
    return out


def check_freeze() -> dict:
    f = MANIFESTS / "revision_freeze_manifest.json"
    if not f.exists():
        raise RuntimeError("no revision freeze manifest: run `freeze` before template scoring")
    frozen = read_json(f)["hashes"]
    now = freeze_hashes()
    diff = [k for k in now if frozen.get(k) != now[k]]
    if diff:
        raise RuntimeError(f"frozen inputs changed since the freeze: {diff}")
    return now
