"""Small rigid-body helpers: quaternions (x, y, z, w), frames, and surface samples of collision shapes."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

import newton


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quat_rot(q, v):
    """Rotate vector(s) v (shape (3,) or (n, 3)) by quaternion q."""
    return Rotation.from_quat(q).apply(v)


def quat_from_frame(x_axis, y_axis):
    """Quaternion of the rotation whose columns are x, y and x cross y (y is orthogonalised against x)."""
    x = np.asarray(x_axis, float)
    x = x / np.linalg.norm(x)
    y = np.asarray(y_axis, float)
    y = y - (y @ x) * x
    y = y / np.linalg.norm(y)
    return Rotation.from_matrix(np.column_stack([x, y, np.cross(x, y)])).as_quat()


def nlerp(q0, q1, u):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    if q0 @ q1 < 0:
        q1 = -q1
    q = (1 - u) * q0 + u * q1
    return q / np.linalg.norm(q)


def transform_points(pose7, pts):
    return Rotation.from_quat(pose7[3:]).apply(pts) + pose7[:3]


def _fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def shape_surface_points(model: newton.Model, s: int, density: float = 2.0e-3) -> np.ndarray:
    """Points on the surface of collision shape s, in its body frame (spacing about `density` m)."""
    t = int(model.shape_type.numpy()[s])
    sc = model.shape_scale.numpy()[s]
    G = newton.GeoType
    if t == int(G.SPHERE):
        r = sc[0]
        n = max(20, int(4 * np.pi * r * r / density**2))
        p = _fib_sphere(n) * r
    elif t == int(G.CAPSULE) or t == int(G.CYLINDER):
        r, hh = sc[0], sc[1]
        na = max(12, int(2 * np.pi * r / density))
        nz = max(2, int(2 * hh / density) + 1)
        a = np.linspace(0, 2 * np.pi, na, endpoint=False)
        z = np.linspace(-hh, hh, nz)
        A, Z = np.meshgrid(a, z)
        p = np.stack([r * np.cos(A).ravel(), r * np.sin(A).ravel(), Z.ravel()], 1)
        if t == int(G.CAPSULE):
            cap = _fib_sphere(max(20, int(4 * np.pi * r * r / density**2))) * r
            p = np.vstack([p, cap[cap[:, 2] > 0] + [0, 0, hh], cap[cap[:, 2] < 0] - [0, 0, hh]])
        else:
            rr = np.linspace(0, r, max(2, int(r / density) + 1))
            R_, A_ = np.meshgrid(rr, a)
            disc = np.stack([(R_ * np.cos(A_)).ravel(), (R_ * np.sin(A_)).ravel()], 1)
            p = np.vstack([p, np.c_[disc, np.full(len(disc), hh)], np.c_[disc, np.full(len(disc), -hh)]])
    elif t == int(G.BOX):
        h = np.asarray(sc[:3])
        pts = []
        for ax in range(3):
            o = [k for k in range(3) if k != ax]
            u = np.linspace(-h[o[0]], h[o[0]], max(2, int(2 * h[o[0]] / density) + 1))
            v = np.linspace(-h[o[1]], h[o[1]], max(2, int(2 * h[o[1]] / density) + 1))
            U, V = np.meshgrid(u, v)
            for sgn in (-1, 1):
                q = np.zeros((U.size, 3))
                q[:, o[0]], q[:, o[1]], q[:, ax] = U.ravel(), V.ravel(), sgn * h[ax]
                pts.append(q)
        p = np.vstack(pts)
    elif t in (int(G.MESH), int(G.CONVEX_MESH)):
        p = np.asarray(model.shape_source[s].vertices, float) * sc
    else:
        return np.zeros((0, 3))
    return transform_points(model.shape_transform.numpy()[s], p)
