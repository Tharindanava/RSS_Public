"""python -m rgvf <stage> [--workers N] [--note ...]   (run from rss_gait_validation_final/code)

Order: tables -> ik -> direct -> checks -> ranges -> freeze -> evaluate -> figures -> report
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
    ap = argparse.ArgumentParser(prog="rgvf")
    ap.add_argument("stage")
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    cmd = "python -m rgvf " + " ".join(shlex.quote(x) for x in (argv or sys.argv[1:]))
    t0 = time.time()
    s = a.stage
    if s == "tables":
        from . import jointkin
        out = {"tables": jointkin.build_tables(), "verify": jointkin.verify()}
    elif s == "ik":
        from . import conditions
        out = conditions.build_and_ik(a.workers)
    elif s == "direct":
        from . import conditions
        out = conditions.run_direct()
    elif s == "checks":
        from . import conditions
        out = conditions.consistency_checks()
    elif s == "ranges":
        from . import rangecheck
        out = rangecheck.run()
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
