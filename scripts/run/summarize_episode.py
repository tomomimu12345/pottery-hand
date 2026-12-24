"""Print the README numbers of one episode folder (metrics.json): shape per stage, failures, clearance and force
tracking per phase.

  python scripts/run/summarize_episode.py out/full
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from pottery_hand.evaluation import bo  # noqa: E402


def r(v, n=1):
    return "-" if v is None else round(v, n)


for d in sys.argv[1:]:
    m = json.load(open(os.path.join(d, "metrics.json")))
    s = m["summary"]
    J, fail, v = bo.evaluate(s)
    st = s["stages"]
    print(f"== {d}  particles {s.get('particles')}  sim {r(s.get('sim_time_s'))} s  wall {r(s.get('wall_clock_total_s', 0) / 60)} min")
    print("objective", r(J, 2), "failure", fail or "none", {k: v for k, v in s["failures"].items() if v is True})
    for k in ("runout_centre_start_mm", "runout_centred_mm", "com_body_centre_start_mm", "com_body_centred_mm",
              "opened_hole_r_mm", "opened_floor_mm"):
        print(" ", k, r(s.get(k), 2))
    for k in ("after1", "after1_rim", "after2", "final"):
        e = st.get(k, {})
        th = e.get("thick") or {}
        print(f"  {k:10s} rim {r(e.get('rim_median_mm'))} wall {r(th.get('mean'))}+-{r(th.get('std'))} min {r(th.get('min'))}"
              f" runout {r(e.get('runout_mm'), 2)} com {r(e.get('com_off_mm'), 2)} flare {r(e.get('flare_mm'))}"
              f" sheet {r(e.get('outer_sheet'), 3)} skirt {r(e.get('skirt'), 3)} lost {r(e.get('detached'), 4)}")
    print("  twist max", r(s["headline"].get("twist_max_deg")))
    for ph, c in (s.get("clearance_mm") or {}).items():
        print(f"  clearance {ph:7s} hands {r(c['hands'])} wheel {r(c['wheel'])}")
    for ph, e in (s.get("force_control") or {}).items():
        print(f"  force {ph:10s} set {r(e.get('F_set_mean'))} meas {r(e.get('F_mean'))} err mean {r(e.get('err_mean'), 2)}"
              f" rms {r(e.get('err_rms'), 2)} at limit {r(e.get('at_limit_s'))} s")
