"""Run one throwing episode from a parameter file and write metrics, logs, particle snapshots and a rendered video.

  python scripts/run/run_episode.py --config configs/full.yaml --out out/full
  python scripts/run/run_episode.py --config configs/fast.yaml --out out/fast --set pull.rise=0.006 --no-render
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pottery_hand import config as C  # noqa: E402
from pottery_hand.episode import run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", default=os.path.join(ROOT, "configs", "full.yaml"))
p.add_argument("--out", default=None, help="output folder (default out/<name>)")
p.add_argument("--set", nargs="*", default=[], help="overrides, e.g. pull.rise=0.006 centre.mode=force")
p.add_argument("--no-render", action="store_true")
args = p.parse_args()

cfg = C.load(args.config, C.parse_set(args.set))
out = args.out or os.path.join(ROOT, "out", cfg["name"])
os.makedirs(out, exist_ok=True)
summary = run(cfg, out)
print(json.dumps({k: summary[k] for k in ("headline", "failures", "wall_clock_s", "sim_time_s", "steps_per_s",
                                          "particles")}, indent=1))
if cfg["output"]["render"] and not args.no_render:
    from pottery_hand.render import render_episode

    render_episode(out, video=os.path.join(out, "episode.mp4"))
