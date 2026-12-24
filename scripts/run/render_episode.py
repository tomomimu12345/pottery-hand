"""Render an episode folder (snaps.npz + metrics.json) as stills and an mp4 with the full hands.

  python scripts/run/render_episode.py out/full [--camera overview|close|side] [--every 1] [--no-video]
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pottery_hand.render import render_episode  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--camera", default="overview")
p.add_argument("--every", type=int, default=1)
p.add_argument("--no-video", action="store_true")
a = p.parse_args()
video = None if a.no_video else os.path.join(a.out, f"episode_{a.camera}.mp4")
render_episode(a.out, video=video, every=a.every, camera=a.camera)
print("done", video)
