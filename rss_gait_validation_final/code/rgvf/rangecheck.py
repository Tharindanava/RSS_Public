"""Template-free: share of samples at or beyond the generic model's coordinate ranges, per condition.
OpenSense IK clamps coordinates to these ranges; the direct method does not, so out-of-range samples show where
the assigned segment frames imply anatomically impossible joint angles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .conditions import eval_bouts, mot_path
from .paths import RESULTS, activate, config, orig_config

activate()
from rgv import opensense as os_  # noqa: E402
from rgv.paths import MODEL_GENERIC  # noqa: E402


def run() -> dict:
    osim = os_._osim()
    model = osim.Model(str(MODEL_GENERIC))  # keep a reference: the coordinate set is owned by the model
    cs = model.getCoordinateSet()
    ev = orig_config()["evaluation"]
    coords = [f"{c}_{s}" for s in ev["sides"] for c in ev["scored_coordinates"]]
    lim = {c: (np.degrees(cs.get(c).getRangeMin()), np.degrees(cs.get(c).getRangeMax())) for c in coords}
    rows = []
    for _, b in eval_bouts().iterrows():
        for cond in config()["order"]:
            t = os_.read_mot(mot_path(b.bout_id, cond))
            for c in coords:
                if c not in t["columns"]:
                    continue
                y = os_.coordinate_deg(t, c)
                lo, hi = lim[c]
                rows.append({"bout_id": b.bout_id, "participant": b.participant, "condition": cond, "coordinate": c,
                             "range_lo_deg": lo, "range_hi_deg": hi, "n": len(y),
                             "n_at_or_beyond": int(np.sum((y <= lo + 0.01) | (y >= hi - 0.01)))})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "coordinate_range_contact.csv", index=False)
    d["joint"] = d.coordinate.str.replace("_[lr]$", "", regex=True)
    s = d.groupby(["condition", "joint"])[["n", "n_at_or_beyond"]].sum()
    s["pct"] = 100 * s.n_at_or_beyond / s.n
    tab = s.pct.unstack()
    tot = d.groupby("condition")[["n", "n_at_or_beyond"]].sum()
    tab["all"] = 100 * tot.n_at_or_beyond / tot.n
    tab.to_csv(RESULTS / "coordinate_range_contact_summary.csv")
    return {"pct_all": tab["all"].round(2).to_dict()}
