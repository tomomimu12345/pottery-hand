"""Clearance between the two hands, and between each hand and the wheel, from the collision shapes.

The hands are kinematic and the simulation does not collide them with each other or with the wheel, so overlap has
to be checked separately. Every collision shape of a hand (forearm and wrist included) is sampled on its surface
(about 1.5 mm spacing) and the samples of one hand are evaluated in the signed distance function of every shape of
the other. The minimum over all pairs is the clearance: negative means one hand passes through the other. Touching
(about zero) is allowed. Mesh shapes are treated as their convex hulls; outside a hull the plane distance is a
lower bound of the true distance, inside it is exact, so the sign is always right.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

import newton

G = newton.GeoType


class _Shape:
    """One collision shape: body, type, scale, local transform, surface samples (shape frame), hull planes."""

    def sdf(self, p):
        """Signed distance of points p (n, 3) given in the shape's local frame."""
        t, sc = self.type, self.scale
        if t == int(G.SPHERE):
            return np.linalg.norm(p, axis=1) - sc[0]
        if t == int(G.BOX):
            q = np.abs(p) - sc[:3]
            return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)
        if t == int(G.CAPSULE):
            z = np.clip(p[:, 2], -sc[1], sc[1])
            return np.linalg.norm(p - np.c_[np.zeros((len(p), 2)), z], axis=1) - sc[0]
        if t == int(G.CYLINDER):
            d = np.c_[np.hypot(p[:, 0], p[:, 1]) - sc[0], np.abs(p[:, 2]) - sc[1]]
            return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(d.max(1), 0.0)
        if self.planes is not None:
            n, d = self.planes
            return (p @ n.T - d).max(1)
        return np.full(len(p), np.inf)


def _local_samples(model, s, density):
    from .geometry import shape_surface_points

    tf = model.shape_transform.numpy()[s]
    p = shape_surface_points(model, s, density)
    return Rotation.from_quat(tf[3:]).inv().apply(p - tf[:3])


class _Placed:
    def __init__(self, sh, c, R):
        self.sh, self.c, self.R, self._p = sh, c, R, None

    @property
    def pts(self):
        if self._p is None:
            self._p = self.sh.local_pts @ self.R.T + self.c
        return self._p


class Separation:
    """Clearance of hand L to hand R and of each hand to the wheel, from the world body poses (body_q, (nb, 7))."""

    def __init__(self, model, hands: dict, wheel_shape: int, density=2.5e-3):
        flags = model.shape_flags.numpy()
        self.groups = {}
        for nm, h in hands.items():
            shapes = []
            for s in range(h.s0, h.s0 + h.ns):
                if not flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES):
                    continue
                sh = _Shape.__new__(_Shape)
                sh.s = s
                # forearm and wrist are big and far from the work: coarser samples
                dens = 2 * density if h.labels[int(model.shape_body.numpy()[s]) - h.b0] in ("forearm", "wrist") else density
                sh.body = int(model.shape_body.numpy()[s])
                sh.type = int(model.shape_type.numpy()[s])
                sh.scale = np.asarray(model.shape_scale.numpy()[s], float)
                tf = model.shape_transform.numpy()[s]
                sh.tpos, sh.tquat = np.asarray(tf[:3], float), np.asarray(tf[3:], float)
                sh.planes = None
                if sh.type in (int(G.MESH), int(G.CONVEX_MESH)):
                    v = np.asarray(model.shape_source[s].vertices, float) * sh.scale
                    hull = trimesh.convex.convex_hull(v)
                    sh.planes = (np.asarray(hull.face_normals),
                                 np.einsum("ij,ij->i", hull.face_normals, hull.vertices[hull.faces[:, 0]]))
                    n = max(40, int(hull.area / dens**2))
                    sh.local_pts = trimesh.sample.sample_surface_even(hull, n, seed=0)[0]
                else:
                    sh.local_pts = _local_samples(model, s, dens)
                if len(sh.local_pts) == 0:
                    continue
                sh.radius = float(np.linalg.norm(sh.local_pts, axis=1).max())
                sh.label = h.labels[sh.body - h.b0]
                shapes.append(sh)
            self.groups[nm] = shapes
        w = _Shape.__new__(_Shape)
        w.s, w.body, w.type = wheel_shape, int(model.shape_body.numpy()[wheel_shape]), int(G.CYLINDER)
        w.scale = np.asarray(model.shape_scale.numpy()[wheel_shape], float)
        tf = model.shape_transform.numpy()[wheel_shape]
        w.tpos, w.tquat, w.planes, w.label = np.asarray(tf[:3], float), np.asarray(tf[3:], float), None, "wheel"
        w.radius = float(np.hypot(w.scale[0], w.scale[1]))
        self.wheel = w

    @staticmethod
    def _pose(sh, bq):
        b = bq[sh.body]
        R = Rotation.from_quat(b[3:])
        return R.apply(sh.tpos) + b[:3], (R * Rotation.from_quat(sh.tquat)).as_matrix()

    def _world(self, nm, bq):
        """Shape poses of a hand; the surface samples are transformed lazily (only for shapes near the other)."""
        out = []
        for sh in self.groups[nm]:
            c, R = self._pose(sh, bq)
            out.append(_Placed(sh, c, R))
        return out

    CAP = 0.10  # clearances above 100 mm are reported as 100 mm

    def _min(self, A, B):
        """Minimum distance between two groups of shapes: shape pairs in the order of their bounding-sphere lower
        bound, the samples of each in the SDF of the other, until the lower bound exceeds the best so far.
        Returns (distance, label in A, label in B)."""
        CA = np.array([a.c for a in A])
        CB = np.array([b.c for b in B])
        rA = np.array([a.sh.radius for a in A])
        rB = np.array([b.sh.radius for b in B])
        lb = np.linalg.norm(CA[:, None] - CB[None], axis=2) - rA[:, None] - rB[None]
        order = np.argsort(lb, axis=None)
        best = (self.CAP, "", "")
        for k in order:
            i, j = divmod(int(k), len(B))
            if lb[i, j] >= best[0]:
                break
            a_, b_ = A[i], B[j]
            sa, ca, Ra, sb, cb, Rb = a_.sh, a_.c, a_.R, b_.sh, b_.c, b_.R
            d = min(sb.sdf((a_.pts - cb) @ Rb).min(), sa.sdf((b_.pts - ca) @ Ra).min())
            if d < best[0]:
                best = (float(d), sa.label, sb.label)
        return best

    def __call__(self, bq):
        bq = np.asarray(bq, float)
        W = {nm: self._world(nm, bq) for nm in self.groups}
        names = list(self.groups)
        out = {}
        if len(names) == 2:
            out["hands"] = self._min(W[names[0]], W[names[1]])
        w = self.wheel
        if w.body >= 0:
            cw, Rw = self._pose(w, bq)
        else:
            cw, Rw = w.tpos, Rotation.from_quat(w.tquat).as_matrix()
        for nm in names:
            best = (self.CAP, "", "wheel")
            for a_ in W[nm]:
                # the wheel is a flat disc: only shapes reaching down to near its top can touch it
                if a_.c[2] - a_.sh.radius - (cw[2] + w.scale[1]) >= best[0]:
                    continue
                d = float(w.sdf((a_.pts - cw) @ Rw).min())
                if d < best[0]:
                    best = (d, a_.sh.label, "wheel")
            out[f"{nm}_wheel"] = best
        return out
