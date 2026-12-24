"""Kinematic Shadow Hands: loading, joint poses, forward kinematics, placement by contact features.

Each hand is loaded from the unchanged MuJoCo Menagerie MJCF with a fixed base. All its bodies are kinematic: a
phase gives a fixed joint configuration and a mount pose (position and orientation of the forearm frame), and the
episode writes every body pose and velocity into the simulation state each substep.

Hand frame at the identity mount with all joints at zero (measured): the forearm is at the origin, the fingers
point along +x, the palm faces `palm_normal` (computed from the finger flexion direction).
"""

from __future__ import annotations

import os

import numpy as np
import warp as wp

import newton

from .geometry import quat_from_frame, quat_mul, quat_rot, shape_surface_points

HAND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "third_party",
                        "shadow_hand")
FINGERS = ("FF", "MF", "RF", "LF", "TH")

# Bodies whose collision shapes may touch clay. Forearm and wrist shapes never collide with the clay.
CLAY_BODIES = ("palm", "ffknuckle", "ffproximal", "ffmiddle", "ffdistal", "mfknuckle", "mfproximal", "mfmiddle",
               "mfdistal", "rfknuckle", "rfproximal", "rfmiddle", "rfdistal", "lfmetacarpal", "lfknuckle", "lfproximal",
               "lfmiddle", "lfdistal", "thproximal", "thhub", "thmiddle", "thdistal")


def short(label: str) -> str:
    return label.rsplit("/", 1)[-1]


class Hand:
    """One Shadow Hand. `side` is "right" or "left"; joint names are given without the rh_/lh_ prefix."""

    def __init__(self, side: str, builder: newton.ModelBuilder, mu: float = 0.05):
        self.side = side
        self.pre = "rh_" if side == "right" else "lh_"
        self.xml = os.path.join(HAND_DIR, f"{side}_hand.xml")
        self.b0, self.s0 = builder.body_count, builder.shape_count
        builder.add_mjcf(self.xml, floating=False, enable_self_collisions=False)
        self.nb, self.ns = builder.body_count - self.b0, builder.shape_count - self.s0
        for i in range(self.b0, self.b0 + self.nb):
            builder.body_flags[i] = int(newton.BodyFlags.KINEMATIC)
        labels = [short(builder.body_label[i]) for i in range(self.b0, self.b0 + self.nb)]
        self.labels = [l[3:] for l in labels]  # without prefix
        for s in range(self.s0, self.s0 + self.ns):
            b = builder.shape_body[s] - self.b0
            flags = builder.shape_flags[s]
            if self.labels[b] not in CLAY_BODIES:
                builder.shape_flags[s] = flags & ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
            builder.shape_material_mu[s] = mu
        self.bodies = list(range(self.b0, self.b0 + self.nb))
        # Separate small model (CPU) for forward kinematics, same body order.
        fb = newton.ModelBuilder(up_axis=newton.Axis.Z)
        fb.add_mjcf(self.xml, floating=False, enable_self_collisions=False)
        self.fk_model = fb.finalize(device="cpu")
        self.fk_state = self.fk_model.state()
        self.jq0 = self.fk_model.joint_q.numpy().copy()
        names = [short(l) for l in self.fk_model.joint_label]
        qs = self.fk_model.joint_q_start.numpy()
        self.qidx = {n[3:]: int(qs[i]) for i, n in enumerate(names) if n.startswith(self.pre)}
        self.com = self.fk_model.body_com.numpy()
        self._cache = {}
        # Collision surface samples per body (body frame), only clay-colliding shapes.
        sb = self.fk_model.shape_body.numpy()
        fl = self.fk_model.shape_flags.numpy()
        self.samples = {}
        for s in range(self.fk_model.shape_count):
            if not fl[s] & int(newton.ShapeFlags.COLLIDE_SHAPES):
                continue
            nm = self.labels[sb[s]]
            if nm not in CLAY_BODIES:
                continue
            p = shape_surface_points(self.fk_model, s)
            self.samples[nm] = np.vstack([self.samples[nm], p]) if nm in self.samples else p
        # Hand directions at the identity mount.
        p_prox = self.local_fk({})[self.labels.index("ffproximal"), :3]
        p_mid0 = self.local_fk({})[self.labels.index("ffmiddle"), :3]
        p_mid1 = self.local_fk({"FFJ3": 1.5708})[self.labels.index("ffmiddle"), :3]
        self.finger_dir = (p_mid0 - p_prox) / np.linalg.norm(p_mid0 - p_prox)
        n = p_mid1 - p_prox
        n -= (n @ self.finger_dir) * self.finger_dir
        self.palm_normal = n / np.linalg.norm(n)

    def body(self, name: str) -> int:
        return self.b0 + self.labels.index(name)

    # ---------------------------------------------------------------- kinematics
    def local_fk(self, joints: dict) -> np.ndarray:
        """Body poses (nb, 7) in the mount frame for a joint configuration (missing joints = 0)."""
        key = tuple(sorted((k, round(float(v), 6)) for k, v in joints.items()))
        if key in self._cache:
            return self._cache[key]
        q = self.jq0.copy()
        for k, v in joints.items():
            q[self.qidx[k]] = v
        self.fk_state.joint_q.assign(q)
        newton.eval_fk(self.fk_model, self.fk_state.joint_q, self.fk_state.joint_qd, self.fk_state)
        out = self.fk_state.body_q.numpy().copy()
        if len(self._cache) > 4000:
            self._cache.clear()
        self._cache[key] = out
        return out

    def world(self, pos, quat, joints) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        loc = self.local_fk(joints)
        out = np.empty_like(loc)
        Rm = Rotation.from_quat(quat)
        out[:, :3] = Rm.apply(loc[:, :3]) + pos
        out[:, 3:] = (Rm * Rotation.from_quat(loc[:, 3:])).as_quat()
        return out

    def com_world(self, bq):
        from scipy.spatial.transform import Rotation

        return Rotation.from_quat(bq[:, 3:]).apply(self.com) + bq[:, :3]

    def palm_frame(self, joints=None):
        """Finger direction and palm normal of the palm body in the mount frame for the given joints (the wrist
        joints WRJ1 and WRJ2 turn the palm relative to the forearm)."""
        if not joints or not any(k.startswith("WRJ") for k in joints):
            return self.finger_dir, self.palm_normal
        from scipy.spatial.transform import Rotation

        i = self.labels.index("palm")
        R0 = Rotation.from_quat(self.local_fk({})[i, 3:])
        R1 = Rotation.from_quat(self.local_fk({k: v for k, v in joints.items() if k.startswith("WRJ")})[i, 3:])
        Rd = R1 * R0.inv()
        return Rd.apply(self.finger_dir), Rd.apply(self.palm_normal)

    def orientation(self, finger_dir, palm_normal, joints=None):
        """Mount quaternion that points the straight fingers along finger_dir with the palm facing palm_normal
        (for the palm as turned by the wrist joints in `joints`; the forearm then follows from the wrist angles)."""
        fd, pn = self.palm_frame(joints)
        q_loc = quat_from_frame(fd, pn)
        q_w = quat_from_frame(finger_dir, palm_normal)
        return quat_mul(q_w, q_loc * np.array([-1, -1, -1, 1]))

    def points(self, quat, joints, bodies=None, pos=(0.0, 0.0, 0.0)) -> np.ndarray:
        """World samples of the collision surface of the named bodies (all clay bodies by default)."""
        bq = self.world(np.asarray(pos, float), quat, joints)
        out = []
        for nm, p in self.samples.items():
            if bodies is not None and nm not in bodies:
                continue
            i = self.labels.index(nm)
            out.append(quat_rot(bq[i, 3:], p) + bq[i, :3])
        return np.vstack(out)

    def feature(self, quat, joints, bodies, direction, tol=0.0015):
        """Contact point of a feature at the mount origin: the centre of the samples of `bodies` that lie within
        `tol` of the extreme along `direction`."""
        p = self.points(quat, joints, bodies)
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        h = p @ d
        return p[h > h.max() - tol].mean(0)
