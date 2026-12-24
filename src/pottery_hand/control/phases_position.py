"""Throwing phases as segment lists: centring, coning down, opening, wall pulls and rim compression.

Hand poses are fixed joint configurations per phase. A hand is placed by "anchors": the centre of the extreme
collision-surface samples of some finger bodies along a direction is put at a world coordinate. Inside and outside
the wall the placement is radial: the fingertip pads (inside) or the knuckle (outside) are put on a given radius,
which is what the wheel turns them against.
"""

from __future__ import annotations

import numpy as np

from ..evaluation import metrics as M
from .timeline import Call, ForceClose, Hold, Lin, PoseMove, Rise

CURL = {"J3": 1.5, "J2": 1.5, "J1": 1.2}


def fingers(names, **j):
    return {f"{n}{k}": v for n in names for k, v in j.items()}


# Joint poses (no prefix). Thumb tucked unless stated.
TUCK = {"THJ4": 1.1, "THJ1": 0.8, "THJ2": 0.3}
POSES = {
    "side": {**fingers(("FF", "MF", "RF", "LF"), J3=0.05, J2=0.1, J1=0.1), "THJ4": 0.3},
    "top": {**fingers(("FF", "MF", "RF", "LF"), J3=0.05, J2=0.05, J1=0.0), "THJ4": 0.0},
    "open": {**fingers(("MF", "RF", "LF"), **CURL), **TUCK},  # index finger straight
    "inner": {**fingers(("FF", "MF"), J3=0.0, J2=0.35, J1=0.45), **fingers(("RF", "LF"), **CURL), **TUCK},
    # loose fist, palm down, index side toward the pot: the radial side of the index PIP joint is the knuckle
    "knuckle": {**fingers(("FF",), J3=1.45, J2=1.5708, J1=0.9), **fingers(("MF", "RF", "LF"), J3=1.5708, J2=1.5708,
                                                                         J1=1.2), "THJ5": 0.5, "THJ4": 1.2, "THJ2": 0.5,
                "THJ1": 0.9},
    "rim": {**fingers(("MF", "RF", "LF"), **CURL), **TUCK},
}
X, Y, Z = np.eye(3)
PARK_Z = 0.22  # above the wheel


class Placer:
    """Placement helpers for one hand in one fixed pose and orientation."""

    def __init__(self, hand, quat, joints):
        self.h, self.q, self.j = hand, quat, joints

    def pose(self, pos):
        return (np.asarray(pos, float), self.q, self.j)

    def anchor(self, anchors):
        """anchors: list of (bodies, direction, axis, value). Sets pos[axis] so the feature's coordinate = value."""
        pos = np.zeros(3)
        for bodies, d, ax, val in anchors:
            if d is None:  # centre of the bounding box of the bodies' samples
                P = self.h.points(self.q, self.j, bodies)
                f = 0.5 * (P.min(0) + P.max(0))
            else:
                f = self.h.feature(self.q, self.j, bodies, d)
            pos[ax] = val - f[ax]
        return pos

    def lowest(self, pos):
        return float(self.h.points(self.q, self.j, None, pos)[:, 2].min())

    def radial_table(self, bodies, mode, direction, side=-1):
        """Mount x offset -> outermost (mode max) or innermost (mode min) radius of the bodies' samples, for the
        feature put at y = 0. Returns a function radius -> mount x (feature on the `side` of the axis, -1 or +1)."""
        f = self.h.feature(self.q, self.j, bodies, direction)
        P = self.h.points(self.q, self.j, bodies) - [0.0, f[1], 0.0]
        xs = side * np.linspace(0.15, 0.0, 1501) - f[0]  # feature x from side * 0.15 to 0
        R = np.array([(np.hypot(P[:, 0] + x, P[:, 1]).max() if mode == "max" else
                       np.hypot(P[:, 0] + x, P[:, 1]).min()) for x in xs])
        # keep the branch where moving the feature away from the axis increases the radius
        k = int(np.argmin(R))
        Rs, Xs = R[: k + 1][::-1], xs[: k + 1][::-1]

        def solve(r):
            return float(np.interp(r, Rs, Xs))

        return solve, -f[1]


def park_pose(pose, top):
    p, q, j = pose
    return (np.array([p[0], p[1], top + PARK_Z + max(0.0, p[2] - top)]), q, j)


def via_park(top, targets, t_lift=0.3, t_move=0.5, t_down=0.4, drop=None, margin=0.020, turn_first=False):
    """Segments that lift the tools to the park height, move them over their targets, and lower them onto the
    targets. targets(ctx) -> {actor: pose} is evaluated once, when the lift starts. drop(actor, pose) gives how far
    the tool reaches below its mount; with it, the park height keeps the whole tool 20 mm above the clay, in the
    current and in the target posture."""
    cache = {}

    def park_z(c, a, poses):
        z = top + PARK_Z
        if drop is not None:
            z = max(z, c.meas["rim_z"] + margin + max(drop(a, p) for p in poses))
        return z

    def lift(c):
        # targets() may write ctx.pose and install the phase layout; neither may act before the tools arrive
        layout, now = c.layout, dict(c.pose)
        cache["t"] = targets(c)
        c.layout = layout
        c.pose.update(now)
        cache["z"] = {a: park_z(c, a, (now[a], cache["t"][a])) for a in cache["t"]}
        return {a: (np.array([now[a][0][0], now[a][0][1], max(now[a][0][2], cache["z"][a])]), now[a][1], now[a][2])
                for a in cache["t"]}

    def over(c):
        return {a: (np.array([p[0][0], p[0][1], max(p[0][2], cache["z"][a])]), p[1], p[2])
                for a, p in cache["t"].items()}

    def turn(c):  # turn into the target posture where the tool is, at the park height
        return {a: (c.pose[a][0].copy(), p[1], p[2]) for a, p in cache["t"].items()}

    segs = [PoseMove(lift, t_lift)] + ([PoseMove(turn, t_move)] if turn_first else [])
    return segs + [PoseMove(over, t_move), PoseMove(lambda c: cache["t"], t_down)]


class Planner:
    def __init__(self, scene, cfg):
        self.sc, self.cfg = scene, cfg
        self.top = scene.top
        self.hands = cfg["tools"] == "hands"
        if self.hands:
            L, R = scene.actors["L"].hand, scene.actors["R"].hand
            self.L, self.R = L, R
            self.P = {
                # The potter sits at +y, so the right hand works on the -x side (the potter's right).
                "centre_R": Placer(R, R.orientation(-Y, X), POSES["side"]),
                "centre_L": Placer(L, L.orientation(-Y, -X), POSES["side"]),
                "cone_R": Placer(R, R.orientation(-Y, -Z), POSES["top"]),
                "open_R": Placer(R, R.orientation(-Z, X), POSES["open"]),
                "open_L": Placer(L, L.orientation(-Z, -X), POSES["open"]),
                "inner_L": Placer(L, L.orientation(-Z, -X), POSES["inner"]),
                # fist tilted 26 deg so that the index PIP joint, not the whole finger, leads toward the wall
                "knuckle_R": Placer(R, R.orientation(-Y, [np.sin(0.45), 0, -np.cos(0.45)]), POSES["knuckle"]),
                "rim_R": Placer(R, R.orientation([0, -np.cos(0.35), -np.sin(0.35)], [0, np.sin(0.35), -np.cos(0.35)]),
                                POSES["rim"]),
            }
        self.pull_i = 0
        self.rim_i = 0

    def drop(self, a, pose):
        """How far an actor reaches below its mount in a pose."""
        if not self.hands:
            return 0.02
        h = self.sc.actors[a].hand
        return -float(h.points(pose[1], pose[2])[:, 2].min())

    # ------------------------------------------------------------ initial poses
    def initial_poses(self):
        top = self.top
        if self.hands:
            pr = self.P["centre_R"]
            pl = self.P["centre_L"]
            return {"R": (np.array([0.25, -0.15, top + PARK_Z]), pr.q, pr.j),
                    "L": (np.array([-0.25, -0.15, top + PARK_Z]), pl.q, pl.j)}
        qid = np.array([0, 0, 0, 1.0])
        return {k: (np.array([-0.0325, 0.0, top + 0.20]), qid, None) for k in self.sc.actors}

    def build(self):
        segs = []
        for ph in self.cfg["sequence"]:
            segs += getattr(self, ph)()
        segs.append(Call(lambda c: c.set_phase("end")))
        segs.append(Hold(0.8))
        return segs

    # ------------------------------------------------------------ centring (two palms through the axis)
    def _centre_layout(self, ctx):
        c = self.cfg["centre"]
        for nm, sgn in (("R", -1.0), ("L", 1.0)):
            pl = self.P[f"centre_{nm}"]
            if nm not in self._cl_cache:
                n = -sgn * X
                # Thumb side up, little finger at the base. The palm is lowered until its lowest point is z_bottom
                # above the wheel; the part of the palm and fingers below the lump top sets the contact radius.
                pos = np.zeros(3)
                pos[2] = self.top + c["z_bottom"] - pl.lowest(pos)
                P = pl.h.points(pl.q, pl.j, ["palm", "lfmetacarpal", "ffproximal", "mfproximal", "rfproximal",
                                             "lfproximal"], pos)
                P = P[P[:, 2] < self.top + self.cfg["clay"]["height"] - 0.005]
                h_ = P @ n
                band = P[h_ > h_.max() - 0.0015]
                pos[0] -= band[:, 0].mean()
                pos[1] -= band[:, 1].mean()
                self._cl_band = band

                self._cl_cache[nm] = pos
            pos = self._cl_cache[nm].copy()
            pos[0] += sgn * ctx.s["r"]
            ctx.pose[nm] = pl.pose(pos)

    def centre(self):
        c = self.cfg["centre"]
        self._cl_cache = {}
        R0 = self.cfg["clay"]["radius"] + abs(self.cfg["clay"]["offset"])

        def setup(ctx):
            ctx.set_phase("centre")
            ctx.s = {"r": R0 + 0.015}
            ctx.layout = self._centre_layout

        def first(ctx):
            ctx.s = {"r": R0 + 0.015}
            self._centre_layout(ctx)
            return {k: ctx.pose[k] for k in ("L", "R")}

        segs = [Call(lambda ctx: ctx.set_phase("spin")), Hold(0.6)]
        segs += [Call(lambda ctx: setattr(ctx, "layout", None))] + via_park(self.top, first, drop=self.drop)
        segs += [Call(setup), Call(lambda ctx: ctx.mark("centre_start")),
                 Lin({"r": R0 + 0.001}, dur=1.0)]
        if c["mode"] == "force":
            segs.append(ForceClose(c["force"], c["gain"], c["close_speed"], c["r_target"], c["hold"]))
        else:
            segs += [Lin({"r": c["r_target"]}, speed=c["close_speed"]), Hold(c["hold"])]
        segs += [Lin(lambda ctx: {"r": ctx.s["r"] + c["release"]}, speed=c["release_speed"]),
                 Call(lambda ctx: ctx.mark("centred"))]
        return segs

    # ------------------------------------------------------------ coning down (right palm on top, left braces)
    def _cone_layout(self, ctx):
        pl = self.P["cone_R"]
        pos = self._cone_base.copy()
        pos[2] += ctx.s["h"]
        ctx.pose["R"] = pl.pose(pos)

    def cone(self):
        c = self.cfg["cone"]
        pl = self.P["cone_R"]
        self._cone_base = pl.anchor([(["palm"], -Z, 0, 0.0), (["palm"], -Z, 1, 0.0), (["palm"], -Z, 2, self.top)])

        def first(ctx):
            ctx.s = {"h": ctx.meas["rim_z"] - self.top + 0.004}
            ctx.layout = self._cone_layout
            self._cone_layout(ctx)
            out = {"R": ctx.pose["R"]}
            if not c["brace"]:
                out["L"] = park_pose(ctx.pose["L"], self.top)
            return out

        segs = [Call(lambda ctx: ctx.set_phase("cone")), Call(lambda ctx: setattr(ctx, "layout", None))]
        segs += via_park(self.top, first, drop=self.drop)
        segs += [Call(lambda ctx: setattr(ctx, "layout", self._cone_layout)),
                 Lin({"h": c["height"]}, speed=c["speed"]), Hold(c["hold"]),
                 Lin(lambda ctx: {"h": ctx.s["h"] + 0.015}, dur=0.6), Call(lambda ctx: ctx.mark("coned"))]
        return segs

    # ------------------------------------------------------------ opening (both index fingers, symmetric)
    def _open_layout(self, ctx):
        u, z = ctx.s["u"], ctx.s["z"]
        for nm in ("R", "L"):
            pl = self.P[f"open_{nm}"]
            base, x0, x1 = self._open_geo[nm]
            pos = base.copy()
            pos[0] += (1 - u) * x0 + u * x1
            pos[1] += -np.sign(x0) * self.cfg["open"]["e"]  # the two fingertips pass each other in y
            pos[2] += z
            ctx.pose[nm] = pl.pose(pos)

    def open(self):
        """Both index fingertips press down at +/- d0 from the axis (the spinning clay turns this into one hole),
        then move apart symmetrically to widen the hole. Symmetric, so the side loads on the lump cancel."""
        c = self.cfg["open"]
        tips = ["ffdistal"]
        self._open_geo = {}
        for nm, sgn in (("R", 1.0), ("L", -1.0)):
            pl = self.P[f"open_{nm}"]
            base = pl.anchor([(tips, -Z, 0, 0.0), (tips, -Z, 1, 0.0), (tips, -Z, 2, self.top)])
            solve, _ = pl.radial_table(tips + ["ffmiddle"], "max", sgn * X, side=int(sgn))
            x1 = solve(c["r_hole"]) - base[0]
            self._open_geo[nm] = (base, sgn * c["d0"], x1)

        def first(ctx):
            ctx.s = {"u": 0.0, "z": ctx.meas["rim_z"] - self.top + 0.003}
            ctx.layout = self._open_layout
            self._open_layout(ctx)
            return {"R": ctx.pose["R"], "L": ctx.pose["L"]}

        widen = abs(self._open_geo["R"][2] - self._open_geo["R"][1])
        segs = [Call(lambda ctx: ctx.set_phase("open")), Call(lambda ctx: setattr(ctx, "layout", None))]
        segs += via_park(self.top, first, drop=self.drop)
        segs += [Call(lambda ctx: setattr(ctx, "layout", self._open_layout)),
                 Lin({"z": c["floor"]}, speed=c["speed"]), Hold(c["hold"]),
                 Lin({"u": 1.0}, dur=widen / c["widen_speed"]), Hold(0.3),
                 Lin(lambda ctx: {"z": ctx.meas["rim_z"] - self.top + 0.015}, speed=0.02),
                 Call(lambda ctx: ctx.mark("opened"))]
        return segs

    # ------------------------------------------------------------ wall pull
    def _pull_layout_hands(self, ctx):
        s = ctx.s
        lead = self.cfg["pull"]["outer_lead"]
        r_in, r_out = s["mid"] - 0.5 * s["gap"], s["mid"] + 0.5 * s["gap"]
        pL, pR = self.P["inner_L"], getattr(self, "_outer_R", self.P["knuckle_R"])
        posL = np.array([self._solveL(r_in), self._yL, s["z"] + self._zL])
        posR = np.array([self._solveR(r_out), self._yR, s["z"] - lead + self._zR])
        ctx.pose["L"] = pL.pose(posL)
        ctx.pose["R"] = pR.pose(posR)

    def _pull_layout_caps(self, ctx):
        s = ctx.s
        lead = self.cfg["pull"]["outer_lead"]
        ri, ro = self.sc.actors["inner"].radius, self.sc.actors["outer"].radius
        qid = np.array([0, 0, 0, 1.0])
        ctx.pose["inner"] = (np.array([-(s["mid"] - 0.5 * s["gap"] - ri), 0.0, s["z"]]), qid, None)
        ctx.pose["outer"] = (np.array([-(s["mid"] + 0.5 * s["gap"] + ro), 0.0, s["z"] - lead]), qid, None)

    def pull(self):
        c = self.cfg["pull"]
        i = self.pull_i
        self.pull_i += 1
        gap = c["gaps_mm"][min(i, len(c["gaps_mm"]) - 1)] * 1e-3
        top = self.top
        floor = self._floor()
        if self.hands:
            pL, pR = self.P["inner_L"], self.P["knuckle_R"]
            padsL = ["ffdistal", "mfdistal"]
            knR = ["ffproximal", "ffmiddle"]
            self._solveL, self._yL = pL.radial_table(padsL, "max", -X)
            self._solveR, self._yR = pR.radial_table(knR, "min", X)
            self._zL = -pL.h.feature(pL.q, pL.j, padsL, -X)[2]
            self._zR = -pR.h.feature(pR.q, pR.j, knR, X)[2]
            layout = self._pull_layout_hands
            z0 = top + floor + 0.009 + 0.0015  # pad centre: finger radius 9 mm above the floor
            actors = ("L", "R")
        else:
            layout = self._pull_layout_caps
            z0 = top + floor + self.sc.actors["inner"].radius + 0.0015
            actors = ("inner", "outer")

        def open_gap(ctx):
            th = M.wall_profile(ctx.q, top)
            inn, out = th
            sel = (M.ZC > floor + 0.005) & (M.ZC < floor + 0.030) & np.isfinite(inn)
            return float(np.nanmedian(out[sel] - inn[sel])) + 0.004

        state = {}

        def first(ctx):
            if self.hands:
                # wall surfaces from the radius percentiles above the floor (thick walls right after opening are
                # not captured by the core-wall measure); the fingers come down 3 mm clear of both surfaces
                r = np.hypot(ctx.q[:, 0], ctx.q[:, 1])
                z = ctx.q[:, 2] - top
                # wall surfaces in the band where the pull starts; the inner finger enters from above, so it must
                # also clear the narrowest part of the hole (r > 10 mm ignores a thin leftover pillar at the axis)
                lo, ri_min = (z > floor + 0.004) & (z < floor + 0.024) & (r > 0.010) & (r < M.R_MAX), M.R_MAX
                ri, ro = np.percentile(r[lo], 2), np.percentile(r[lo], 98)
                for zb in np.arange(floor + 0.004, ctx.meas["rim_z"] - top - 0.003, 0.004):
                    sel = (z > zb) & (z < zb + 0.004) & (r > 0.010) & (r < M.R_MAX)
                    if sel.sum() > 30:
                        ri_min = min(ri_min, np.percentile(r[sel], 5))
                mid = 0.5 * (ri + ro)
                g = 2 * max(mid - ri_min, ro - mid) + 0.006
            else:
                g, mid = open_gap(ctx), M.wall_mid(ctx.q, top)
            state["open_gap"] = g
            ctx.s = {"gap": g, "z": z0, "mid": mid}
            ctx.layout = layout
            layout(ctx)
            return {a: ctx.pose[a] for a in actors}

        def start_pull(ctx):
            ctx.set_phase(f"pull{i + 1}")
            ctx.layout = layout
            ctx.start_twist()

        if self.hands:
            approach = via_park(top, first, drop=self.drop)
        else:
            approach = [PoseMove(first, 1.0)]
        rise = Rise(top + c["rise_top"], c["rise"], c["slow_zone"], c["slow_rise"], c["release_zone"], None, c["taper"])

        def set_release(ctx):
            rise.open_gap = state["open_gap"]

        segs = [Call(lambda ctx: ctx.set_phase(f"pull{i + 1}")), Call(lambda ctx: setattr(ctx, "layout", None))]
        segs += approach
        segs += [Call(start_pull), Call(set_release), Lin({"gap": gap}, dur=c["close_time"]), Hold(c["settle"]),
                 Call(lambda ctx: ctx.mark(f"pull{i + 1}_closed")), rise,
                 Call(lambda ctx: ctx.end_twist(f"pull{i + 1}")),
                 Lin(lambda ctx: {"gap": state["open_gap"]}, dur=0.4)]
        if self.hands:
            segs += [Call(lambda ctx: setattr(ctx, "layout", None)),
                     PoseMove(lambda ctx: {a: park_pose(ctx.pose[a], top) for a in actors}, 0.8)]
        else:
            segs += [Lin({"z": top + 0.20}, dur=0.6)]
        segs += [Call(lambda ctx: ctx.mark(f"after{i + 1}"))]
        return segs

    def _floor(self):
        c = self.cfg["clay"]
        return c["opened"]["floor"] if c["start"] == "opened" else self.cfg["open"]["floor"]

    # ------------------------------------------------------------ rim compression
    def _rim_layout_hands(self, ctx):
        s = ctx.s
        pos = self._rim_base.copy()
        pos[0] += -s["rx"]
        pos[2] += s["rz"]
        ctx.pose["R"] = self.P["rim_R"].pose(pos)

    def _rim_layout_caps(self, ctx):
        s = ctx.s
        qid = np.array([0, 0, 0, 1.0])
        rr = self.sc.actors["rim"].radius
        ctx.pose["rim"] = (np.array([-s["rx"], 0.0, s["rz"] + rr]), qid, None)
        if self.cfg["rim"]["mode"] == "three":
            r3 = self.sc.actors["rim_in"].radius
            ctx.pose["rim_in"] = (np.array([-(s["rx"] - 0.5 * s["w"] - r3), 0.0, s["rz"] - 0.004]), qid, None)
            ctx.pose["rim_out"] = (np.array([-(s["rx"] + 0.5 * s["w"] + r3), 0.0, s["rz"] - 0.004]), qid, None)

    def rim(self):
        c = self.cfg["rim"]
        i = self.rim_i
        self.rim_i += 1
        top = self.top
        if self.hands:
            pl = self.P["rim_R"]
            pad = ["ffdistal", "ffmiddle"]
            self._rim_base = pl.anchor([(pad, -Z, 0, 0.0), (pad, -Z, 1, 0.0), (pad, -Z, 2, 0.0)])
            layout = self._rim_layout_hands
            actors = ("R",)
        else:
            layout = self._rim_layout_caps
            actors = ("rim", "rim_in", "rim_out") if c["mode"] == "three" else ("rim",)

        def wall_top_thick(ctx):
            inn, out = M.wall_profile(ctx.q, top)
            rim = M.rim_height_median(ctx.q, top)
            sel = (M.ZC > rim - 0.010) & (M.ZC < rim - 0.002) & np.isfinite(inn)
            return float(np.nanmedian(out[sel] - inn[sel])) if sel.any() else 0.008

        def first(ctx):
            w = wall_top_thick(ctx)
            ctx.s = {"rx": M.wall_mid_top(ctx.q, top), "rz": top + M.rim_height(ctx.q, top) + 0.003,
                     "w": w + 0.006}
            ctx.layout = layout
            layout(ctx)
            return {a: ctx.pose[a] for a in actors}

        def press(ctx):
            d = {"rz": top + M.rim_height_median(ctx.q, top) - c["press"]}
            if c["mode"] == "three":
                d["w"] = max(0.003, wall_top_thick(ctx) - 0.001)
            return d

        segs = [Call(lambda ctx: ctx.set_phase(f"rim{i + 1}")), Call(lambda ctx: setattr(ctx, "layout", None))]
        segs += via_park(top, first, drop=self.drop) if self.hands else [PoseMove(first, 0.6)]
        segs += [Call(lambda ctx: setattr(ctx, "layout", layout)), Lin(press, dur=0.5), Hold(c["hold"]),
                 Call(lambda ctx: setattr(ctx, "layout", None)),
                 PoseMove(lambda ctx: {a: park_pose(ctx.pose[a], top) if self.hands else
                                       (np.array([ctx.pose[a][0][0], 0.0, top + 0.20]), ctx.pose[a][1], None)
                                       for a in actors}, 0.4),
                 Call(lambda ctx: ctx.mark(f"after{self._pulls_done(i)}_rim"))]
        return segs

    def finish(self):
        """Finishing tools exist only for the force-controlled hands (phases.py)."""
        return []

    def _pulls_done(self, i):
        return i + 1
