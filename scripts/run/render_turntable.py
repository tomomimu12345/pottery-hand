"""Turn the camera around the finished pot of an episode, so its rim and wall can be seen from every side.

    python scripts/run/render_turntable.py out/transfer/e008_axis_full --out out/turntable/final.mp4
    python scripts/run/render_turntable.py RUN --mark after3_rim --out out/turntable/after3.mp4 --stills out/turntable/

The clay is the last snapshot of snaps.npz (or a mark of marks.npz with --mark). Its surface is built once and the
camera goes round it three times: from the side (pitch -10 deg), from above (-55 deg) and from below (+40 deg),
one turn each over --turn seconds (--pitches picks the views). Only the clay is drawn (no wheel, hands or floor), so
its bottom can be seen. With --stills, four views 90 deg apart are also written as PNG.
Uses the GPU (Warp) for the surface.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import matplotlib.image as mpimg
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import warp as wp  # noqa: E402
from pottery_hand.render import CLAY, SurfaceRenderer  # noqa: E402


class FixedClay(SurfaceRenderer):
    """Renderer that builds the clay surface once and reuses it for every frame."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        # one plain dark background in every direction (the default sky turns blue when seen from below) and no
        # shadows (the hands moved away still cast one)
        bg = (18 / 255, 18 / 255, 22 / 255)  # style.DARK, the background of the video around it
        self.v.renderer.sky_upper = self.v.renderer.sky_lower = bg
        self.v.renderer.draw_shadows = False
        self.v.renderer.draw_sky = False

    def clay_mesh(self, q):
        if getattr(self, "_mesh", None) is None:
            self._mesh = super().clay_mesh(q)
        return self._mesh

    def draw(self, q, body_q, t=0.0):
        """Only the clay: no wheel, hands or floor."""
        m = self.clay_mesh(q)
        self.v.begin_frame(float(t))
        self.v.log_mesh("/clay", wp.array(m.vertices.astype(np.float32), dtype=wp.vec3),
                        wp.array(m.faces.astype(np.int32).ravel(), dtype=wp.int32),
                        normals=wp.array(m.vertex_normals.astype(np.float32), dtype=wp.vec3),
                        color=CLAY, roughness=0.28, metallic=0.0, backface_culling=False)
        self.v.end_frame()
        return self.v.get_frame().numpy()


def camera(top: float, ang_deg: float, pitch: float, dist: float):
    """Camera at azimuth ang_deg around the axis, looking at the middle of the pot."""
    a = np.radians(ang_deg)
    p = np.radians(-pitch)
    zc = top + 0.045
    x, y = dist * np.cos(p) * np.cos(a), dist * np.cos(p) * np.sin(a)
    return (float(x), float(y), float(zc + dist * np.sin(p)), pitch, float((ang_deg + 180.0) % 360.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--mark", default=None, help="a key of marks.npz instead of the last snapshot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--turn", type=float, default=5.0, help="seconds per camera turn")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--dist", type=float, default=0.30)
    ap.add_argument("--stills", default=None, help="folder for four still views")
    ap.add_argument("--pitches", default="-10,-55,40",
                    help="camera pitches in degrees, one turn each (-10 side, -55 above, 40 below)")
    ap.add_argument("--size", default="1440x1080", help="frame size WxH")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.run, "metrics.json")))["config"]
    d = np.load(os.path.join(a.run, "snaps.npz"), allow_pickle=True)
    q = np.load(os.path.join(a.run, "marks.npz"))[a.mark] if a.mark else d["q"][-1]
    body = d["body_q"][-1]
    top = float(cfg["wheel"]["top"])
    w, h = (int(v) for v in a.size.split("x"))
    r = FixedClay(cfg, width=w, height=h)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    n = int(round(a.turn * a.fps))
    with tempfile.TemporaryDirectory() as td:
        k = 0
        for pitch in (float(p) for p in a.pitches.split(",")):
            for i in range(n):
                r.set_camera(camera(top, -90.0 + 360.0 * i / n, pitch, a.dist))
                mpimg.imsave(os.path.join(td, f"f{k:05d}.png"), r.draw(q.astype(np.float32), body, 0.0))
                k += 1
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(a.fps), "-i", os.path.join(td, "f%05d.png"),
                        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", a.out], check=True)
    print("wrote", a.out)
    if a.stills:
        os.makedirs(a.stills, exist_ok=True)
        for ang in (-90, 0, 90, 180):
            r.set_camera(camera(top, ang, -25.0, a.dist))
            f = os.path.join(a.stills, f"view_{ang + 90:03d}deg.png")
            mpimg.imsave(f, r.draw(q.astype(np.float32), body, 0.0))
            print("wrote", f)


if __name__ == "__main__":
    main()
