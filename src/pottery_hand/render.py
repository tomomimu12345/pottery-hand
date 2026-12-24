"""Render saved snapshots: the clay as a smooth wet surface, the wheel, and the full hands (visual meshes).

The particles are splatted onto a grid of half the particle spacing with a Gaussian kernel, the iso-surface is
extracted with Warp marching cubes, smoothed (Taubin) and drawn glossy. The kernel hides single loose particles and
small fragments, so debris is judged from the metrics, not from the picture.
"""

from __future__ import annotations

import json
import os
import subprocess

import matplotlib.image as mpimg
import numpy as np
import trimesh
import warp as wp

import newton
from newton.viewer import ViewerGL

from .sim.scene import add_bodies

CLAY = (0.66, 0.42, 0.37)
CAMERAS = {  # (x, y, z, pitch, yaw); the potter sits at +y, the cameras face the potter
    "overview": (0.0, -0.42, 0.36, -33.0, 90.0),
    "close": (0.0, -0.26, 0.17, -20.0, 90.0),
    "side": (-0.36, -0.05, 0.22, -22.0, 0.0),
}


@wp.kernel
def _splat(pts: wp.array[wp.vec3], lo: wp.vec3, h: float, sig: float, norm: float, rad: int, field: wp.array3d[float]):
    i = wp.tid()
    p = pts[i]
    gx = int((p[0] - lo[0]) / h)
    gy = int((p[1] - lo[1]) / h)
    gz = int((p[2] - lo[2]) / h)
    for a in range(-rad, rad + 1):
        for b in range(-rad, rad + 1):
            for c in range(-rad, rad + 1):
                x = gx + a
                y = gy + b
                z = gz + c
                if x >= 0 and y >= 0 and z >= 0 and x < field.shape[0] and y < field.shape[1] and z < field.shape[2]:
                    node = wp.vec3(lo[0] + float(x) * h, lo[1] + float(y) * h, lo[2] + float(z) * h)
                    r2 = wp.length_sq(node - p)
                    wp.atomic_add(field, x, y, z, norm * wp.exp(-0.5 * r2 / (sig * sig)))


class SurfaceRenderer:
    def __init__(self, cfg, width=960, height=720, sigma=1.6, iso=0.4, camera="overview"):
        self.cfg = cfg
        top = cfg["wheel"]["top"]
        self.top = top
        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        self.wheel, _, self.actors = add_bodies(b, cfg)
        self.model = b.finalize()
        if self.model.shape_color is not None:
            sc = self.model.shape_color.numpy()
            sc[0] = (0.15, 0.15, 0.17)
            sc[1] = (0.42, 0.43, 0.45)
            if cfg["tools"] != "hands":
                sc[2:] = (0.86, 0.66, 0.56)
            self.model.shape_color.assign(sc)
        self.state = self.model.state()
        self.v = ViewerGL(width=width, height=height, headless=True)
        self.v.set_model(self.model)
        self.set_camera(camera)
        sp = cfg["clay"]["spacing"]
        self.h = 0.5 * sp
        self.lo = np.array([-0.09, -0.09, top - 0.004])
        hi = np.array([0.09, 0.09, top + 0.16])
        self.N = np.ceil((hi - self.lo) / self.h).astype(int) + 1
        self.sig = max(sigma * sp, 0.0035)  # 3.5 mm at least: finer kernels show the particle grain as craters
        self.norm = sp**3 / ((2 * np.pi) ** 1.5 * self.sig**3)
        self.rad = int(np.ceil(3 * self.sig / self.h))
        self.field = wp.zeros(tuple(self.N), dtype=float)
        self.iso = iso

    def set_camera(self, name_or_tuple):
        c = CAMERAS[name_or_tuple] if isinstance(name_or_tuple, str) else name_or_tuple
        self.v.set_camera(wp.vec3(*c[:3]), c[3], c[4])

    def clay_mesh(self, q):
        self.field.zero_()
        pts = wp.array(q.astype(np.float32), dtype=wp.vec3)
        wp.launch(_splat, dim=len(q), inputs=[pts, wp.vec3(*self.lo), self.h, self.sig, self.norm, self.rad, self.field])
        verts, idx = wp.MarchingCubes.extract(self.field, self.iso, lower=wp.vec3(*self.lo),
                                              upper=wp.vec3(*(self.lo + (self.N - 1) * self.h)))
        m = trimesh.Trimesh(verts.numpy(), idx.numpy().reshape(-1, 3), process=True)
        trimesh.smoothing.filter_taubin(m, iterations=6)
        # marching cubes leaves a few sliver triangles whose edges span several cells; they show as thin spikes
        tri = m.vertices[m.faces]
        edge = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1)
        if (edge > 4 * self.h).any():
            m.update_faces(edge <= 4 * self.h)
            m.remove_unreferenced_vertices()
        m.fix_normals()
        return m

    def draw(self, q, body_q, t=0.0):
        bq = self.state.body_q.numpy()
        nb = min(len(bq), len(body_q))
        bq[:nb] = body_q[:nb]
        self.state.body_q.assign(bq)
        m = self.clay_mesh(q)
        self.v.begin_frame(float(t))
        self.v.log_state(self.state)
        self.v.log_mesh("/clay", wp.array(m.vertices.astype(np.float32), dtype=wp.vec3),
                        wp.array(m.faces.astype(np.int32).ravel(), dtype=wp.int32),
                        normals=wp.array(m.vertex_normals.astype(np.float32), dtype=wp.vec3),
                        color=CLAY, roughness=0.28, metallic=0.0, backface_culling=False,
                        dynamic=True)  # marching-cubes topology changes every frame
        self.v.end_frame()
        return self.v.get_frame().numpy()


def render_episode(out_dir, video=None, stills=True, every=1, camera="overview", fps=None):
    cfg = json.load(open(os.path.join(out_dir, "metrics.json")))["config"]
    d = np.load(os.path.join(out_dir, "snaps.npz"), allow_pickle=True)
    Q, B, T, PH = d["q"], d["body_q"], d["t"], d["phase"]
    r = SurfaceRenderer(cfg, camera=camera)
    img_dir = os.path.join(out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    if stills:
        # last snapshot of each phase, and the first one
        last = {}
        for k, ph in enumerate(PH):
            last[str(ph)] = k
        for ph, k in list(last.items()) + [("start", 0)]:
            mpimg.imsave(os.path.join(img_dir, f"{camera}_{ph}_t{T[k]:.1f}s.png"), r.draw(Q[k].astype(np.float32), B[k], T[k]))
    if video:
        fdir = video + "_frames"
        os.makedirs(fdir, exist_ok=True)
        n = 0
        for k in range(0, len(Q), every):
            mpimg.imsave(os.path.join(fdir, f"{n:05d}.png"), r.draw(Q[k].astype(np.float32), B[k], T[k]))
            n += 1
        if fps is None:
            fps = max(1, int(round(1.0 / ((T[1] - T[0]) * every))))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "%05d.png"),
                        "-vf", "scale=960:-2", "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p", video], check=True)
        for f in os.listdir(fdir):
            os.remove(os.path.join(fdir, f))
        os.rmdir(fdir)
    return r
