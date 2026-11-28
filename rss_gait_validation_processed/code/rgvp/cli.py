"""python -m rgvp <stage> [--workers N] [--note ...]   (run from rss_gait_validation_processed/code)

Order: modes -> ik -> direct -> sensitivity -> checks -> ranges -> freeze -> evaluate -> figures -> report
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time

from .paths import LOGS


def _log(cmd, out):
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "commands.log", "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "argv": cmd, "result": out}, default=str) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rgvp")
    ap.add_argument("stage")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    cmd = "python -m rgvp " + " ".join(shlex.quote(x) for x in (argv or sys.argv[1:]))
    t0 = time.time()
    s = a.stage
    if s == "modes":
        from . import modes
        out = modes.build()
    elif s == "ik":
        from . import conditions
        out = conditions.build_and_ik(a.workers)
    elif s == "direct":
        from . import conditions
        out = conditions.run_direct()
    elif s == "sensitivity":
        from . import conditions
        out = {c: conditions.build_and_ik(a.workers, c) for c in ("IK_SSA_RSS_OFFSET", "IK_SSA_RSS_CALSIGN")}
        out["DIRECT_SSA_RSS_CALSIGN"] = conditions.run_direct("DIRECT_SSA_RSS_CALSIGN")
    elif s == "checks":
        from . import conditions
        out = conditions.consistency_checks()
    elif s == "ranges":
        from . import evaluate
        out = evaluate.ranges()
    elif s == "freeze":
        from . import evaluate
        out = evaluate.freeze(a.note)
    elif s == "evaluate":
        from . import evaluate
        out = evaluate.run()
    elif s == "figures":
        from . import figures
        out = figures.run()
    elif s == "report":
        from . import report
        out = report.build()
    else:
        raise SystemExit(f"unknown stage {s}")
    out = {"stage": s, "seconds": round(time.time() - t0, 1), **(out if isinstance(out, dict) else {"out": out})}
    _log(cmd, out)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
