"""python -m rgvr <stage> [--workers N]   (run from rss_gait_validation_revision/code)

Order: model-audit -> symmetry -> restarts -> cache -> attitude -> conventions -> functional -> duplicates
       -> injection -> freeze -> ik -> evaluate -> limits -> figures -> report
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
    ap = argparse.ArgumentParser(prog="rgvr")
    ap.add_argument("stage")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    cmd = "python -m rgvr " + " ".join(shlex.quote(x) for x in (argv or sys.argv[1:]))
    t0 = time.time()
    s = a.stage
    if s == "model-audit":
        from . import model_audit
        out = model_audit.run()
    elif s == "symmetry":
        from . import symmetry
        out = symmetry.run(a.workers)
    elif s == "restarts":
        from . import symmetry
        out = symmetry.restart_reanalysis()
    elif s == "cache":
        from . import cache
        out = cache.build(a.workers)
    elif s == "attitude":
        from . import attitude
        out = attitude.audit()
    elif s == "conventions":
        from . import conventions
        out = conventions.run()
    elif s == "functional":
        from . import functional
        out = functional.calibrate()
    elif s == "duplicates":
        from . import diagnostics
        out = diagnostics.duplicates()
    elif s == "injection":
        from . import injection
        out = injection.run(a.workers)
    elif s == "freeze":
        from . import revised
        out = revised.freeze(a.note)
    elif s == "ik":
        from . import revised
        out = revised.ik(a.workers)
    elif s == "evaluate":
        from . import evaluate
        out = evaluate.run()
    elif s == "limits":
        from . import diagnostics
        out = diagnostics.limits_and_offsets()
    elif s == "figures":
        from . import figures
        out = figures.run()
    elif s == "report":
        from . import report
        out = report.build()
    else:
        raise SystemExit(f"unknown stage {s}")
    out = {"stage": s, "runtime_s": round(time.time() - t0, 1), "out": out}
    _log(cmd, out)
    print(json.dumps(out, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
