"""Scene: kinematic wheel, MPM clay, kinematic tools (two Shadow Hands or the capsule tools of the v2 study)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverImplicitMPM

from .hands import Hand

Q_Y = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.5 * np.pi)  # capsule axis z -> world y (wheel tangent at -x)

# capsule tools of the v2 study: name -> (radius, half length)
CAPSULES = {"inner": (0.0065, 0.008), "outer": (0.0045, 0.006), "rim": (0.004, 0.008),
            "rim_in": (0.003, 0.006), "rim_out": (0.003, 0.006)}


@dataclass
class Actor:
    """A kinematic tool: one capsule body, or a whole hand."""

    name: str
    bodies: list
    hand: Hand | None = None
    radius: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros((1, 3)))

    def world(self, pose):
        pos, quat, joints = pose
        if self.hand is not None:
            return self.hand.world(pos, quat, joints)
        return np.array([[*pos, *quat]])

    def com_world(self, bq):
        if self.hand is not None:
            return self.hand.com_world(bq)
        return bq[:, :3]


def clay_points(cfg, rng):
    c = cfg["clay"]
    SP = c["spacing"]
    if c["start"] == "snapshot":  # particle positions saved by an earlier run (marks.npz); stress-free restart
        d = np.load(c["snapshot"], allow_pickle=True)
        return d[c["snapshot_key"]].astype(np.float32)
    if c["start"] == "lump":
        R, H = c["radius"], c["height"]
        g = np.arange(-R, R + 1e-9, SP)
        X, Y, Z = np.meshgrid(g, g, np.arange(0.5 * SP, H, SP), indexing="ij")
        p = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        p = p[np.hypot(p[:, 0], p[:, 1]) <= R]
        p[:, 0] += c["offset"]
    else:
        o = c["opened"]
        g = np.arange(-o["r_out"], o["r_out"] + 1e-9, SP)
        X, Y, Z = np.meshgrid(g, g, np.arange(0.5 * SP, o["height"], SP), indexing="ij")
        p = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        rr = np.hypot(p[:, 0], p[:, 1])
        p = p[(rr <= o["r_out"]) & ((rr >= o["r_in"]) | (p[:, 2] < o["floor"]))]
    p += rng.uniform(-0.2 * SP, 0.2 * SP, p.shape)
    p[:, 2] = np.clip(p[:, 2], 0.3 * SP, None) + cfg["wheel"]["top"]
    return p.astype(np.float32)


def add_bodies(b: newton.ModelBuilder, cfg: dict):
    """Ground, wheel and tools, in the same order for the simulation and for the renderer."""
    w = cfg["wheel"]
    top = w["top"]
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    wheel = b.add_body(xform=wp.transform((0.0, 0.0, top - 0.01), wp.quat_identity()), label="wheel")
    b.add_shape_cylinder(wheel, radius=w["radius"], half_height=0.01,
                         cfg=newton.ModelBuilder.ShapeConfig(mu=1.0, density=1000.0))
    wheel_shape = b.shape_count - 1
    b.body_flags[wheel] = int(newton.BodyFlags.KINEMATIC)
    actors: dict[str, Actor] = {}
    if cfg["tools"] == "hands":
        for side, nm in (("left", "L"), ("right", "R")):
            h = Hand(side, b, mu=cfg["mu"])
            actors[nm] = Actor(nm, h.bodies, hand=h)
    else:
        tcfg = newton.ModelBuilder.ShapeConfig(mu=cfg["mu"], density=1000.0)
        for nm, (r, hh) in CAPSULES.items():
            bb = b.add_body(xform=wp.transform((0.0, 0.0, 0.3), wp.quat_identity()), label=nm)
            b.add_shape_capsule(bb, xform=wp.transform(wp.vec3(0.0), Q_Y), radius=r, half_height=hh, cfg=tcfg)
            b.body_flags[bb] = int(newton.BodyFlags.KINEMATIC)
            actors[nm] = Actor(nm, [bb], radius=r)
    return wheel, wheel_shape, actors


class Scene:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        c, w = cfg["clay"], cfg["wheel"]
        self.top = w["top"]
        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        SolverImplicitMPM.register_custom_attributes(b)
        self.wheel, self.wheel_shape, self.actors = add_bodies(b, cfg)

        rng = np.random.default_rng(cfg["seed"])
        self.q0 = clay_points(cfg, rng)
        SP = c["spacing"]
        n = len(self.q0)
        b.add_particles(pos=[wp.vec3(*q) for q in self.q0], vel=[wp.vec3(0.0)] * n,
                        mass=[c["density"] * SP**3] * n, radius=[0.5 * SP] * n)
        self.n = n
        self.model = m = b.finalize()
        mpm = m.mpm
        mpm.young_modulus.fill_(c["young"])
        mpm.poisson_ratio.fill_(c["poisson"])
        mpm.damping.fill_(0.0)
        mpm.friction.fill_(0.0)  # pressure-independent (cohesive) clay
        yp = max(1.0e6, 10 * c["tensile"])
        mpm.yield_pressure.fill_(yp)
        mpm.tensile_yield_ratio.fill_(c["tensile"] / yp)
        mpm.yield_stress.fill_(c["yield_stress"])
        mpm.viscosity.fill_(c["viscosity"])
        mpm.hardening.fill_(0.0)
        a = mpm.collider_adhesion.numpy()
        a[self.wheel_shape] = c["wheel_adhesion"]
        mpm.collider_adhesion.assign(a)

        s = cfg["solver"]
        sc = SolverImplicitMPM.Config()
        sc.voxel_size = c["voxel"]
        sc.grid_type = "sparse"
        # persistent (rebuildable) sparse grid: avoids allocating and freeing the grid every step, which took more
        # than half of the step time. Capacity: cells touched by the clay, with a large margin for shape change.
        n_cells = int(np.unique(np.floor(self.q0 / c["voxel"]).astype(int), axis=0).shape[0])
        sc.max_active_cell_count = int(s.get("cell_capacity", 6.0) * n_cells) if s.get("cell_capacity", 6.0) > 0 else -1
        sc.strain_basis = "P1d"
        sc.integration_scheme = "gimp"
        sc.max_iterations = s["iterations"]
        sc.tolerance = s["tolerance"]
        sc.carry_residual_strain = "unconverged"
        sc.velocity_basis = "Q1"
        sc.collider_basis = "pic27"
        sc.warmstart_mode = "auto"
        self.solver = SolverImplicitMPM(m, config=sc)
        self.state = m.state()
        self.dt = 1.0 / (s["fps"] * s["substeps"])
        self.omega = w["rpm"] * 2 * np.pi / 60
        # body -> actor index, for splitting the collider impulses per actor
        self.actor_names = list(self.actors)
        self.body_actor = np.full(m.body_count + 1, -1, int)
        for i, nm in enumerate(self.actor_names):
            self.body_actor[self.actors[nm].bodies] = i
        if cfg["tools"] == "hands":
            self.group_bodies = {}
            for nm in ("L", "R"):
                h = self.actors[nm].hand
                for g in ("palm", "ff", "mf", "rf", "lf", "th"):
                    self.group_bodies[f"{nm}_{g}"] = [h.body(l) for l in h.labels
                                                      if (l == "palm" if g == "palm" else l.startswith(g))]
        else:
            self.group_bodies = {}
