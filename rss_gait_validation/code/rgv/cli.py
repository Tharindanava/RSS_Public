"""Command line: python -m rgv <stage> (run from rss_gait_validation/code)."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time

from .paths import LOGS, MANIFESTS, RESULTS, activate, git_revision, software_versions, write_json

PILOT_BOUT = "P01_2025-10-11_T02_ph02"


def _log(cmd: str, out) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "commands.log", "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "argv": cmd, "result": out}, default=str) + "\n")


def main(argv=None) -> None:
    activate()
    ap = argparse.ArgumentParser(prog="rgv")
    ap.add_argument("stage", choices=["inventory", "checks", "prepare", "calibrate", "pilot", "freeze", "ik", "evaluate",
                                      "figures", "report", "all-after-freeze"])
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--note", default="", help="freeze: amendment note (required when re-freezing)")
    a = ap.parse_args(argv)
    cmd = "python -m rgv " + " ".join(shlex.quote(x) for x in (argv or sys.argv[1:]))
    t0 = time.time()
    if a.stage == "inventory":
        from . import inventory
        out = inventory.run()
    elif a.stage == "checks":
        from . import checks
        out = checks.run_all()
        if out["failed"]:
            print("CHECKS FAILED:", out["failed"])
    elif a.stage == "prepare":
        from . import pipeline
        out = pipeline.prepare()
    elif a.stage == "calibrate":
        from . import pipeline
        out = pipeline.calibrate(workers=a.workers)
    elif a.stage == "pilot":
        from . import pipeline, evaluate
        out = pipeline.ik(workers=a.workers, bouts_only=[PILOT_BOUT])
        res = evaluate.ik_residuals()
        out["residual_median_by_branch"] = res[res.bout_id == PILOT_BOUT].groupby("branch").median_deg.median().to_dict()
        write_json(RESULTS / "pilot_summary.json", out)
    elif a.stage == "freeze":
        from . import evaluate
        hashes = evaluate.freeze_hashes()
        f = MANIFESTS / "freeze_manifest.json"
        if f.exists():
            if not a.note:
                raise SystemExit("re-freezing requires --note describing the amendment")
            hist = MANIFESTS / "freeze_history"
            hist.mkdir(exist_ok=True)
            f.rename(hist / f"freeze_manifest_{time.strftime('%Y%m%dT%H%M%S')}.json")
        write_json(f, {"amendment_note": a.note,"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "hashes": hashes,
                                                        "git": git_revision(), "software": software_versions(),
                                                        "note": "frozen before any optical-template agreement was computed"})
        out = hashes
    elif a.stage == "ik":
        from . import evaluate, pipeline
        evaluate.check_freeze()
        out = pipeline.ik(workers=a.workers)
        evaluate.ik_residuals()
    elif a.stage == "evaluate":
        from . import evaluate
        out = evaluate.run()
    elif a.stage == "figures":
        from . import figures
        out = figures.run()
    elif a.stage == "report":
        from . import report
        out = report.run()
    else:
        from . import evaluate, figures, pipeline, report
        evaluate.check_freeze()
        out = {"ik": pipeline.ik(workers=a.workers)}
        evaluate.ik_residuals()
        out["evaluate"] = evaluate.run()
        out["figures"] = figures.run()
        out["report"] = report.run()
    out = {"stage": a.stage, "elapsed_s": round(time.time() - t0, 1), "result": out}
    _log(cmd, out)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
