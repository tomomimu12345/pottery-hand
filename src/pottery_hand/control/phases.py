"""Throwing phases under force control, with hand poses that keep the two Shadow Hands apart.

Each phase places the hands by contact features (as in phases_position.py) but drives the pressing coordinate by
feedback on the measured contact force (timeline.Admit, timeline.PinchRise) instead of a scripted path:

- centring: both palms on the sides, one on each side of the axis, closing together (common mode) by admittance
  on the mean pressing force, low-passed over one wheel turn; they stay symmetric about the axis (stiff in the
  differential mode). Ends when the centre of mass of the clay above com_z_min stays within com_tol of the axis
  for one wheel turn, or at t_max. The palms reach down to about 10 mm above the wheel only (lower, the forearm
  would enter the wheel), so the foot below stays off centre.
- coning: the right palm presses down on the top with a force set-point down to a height limit. The left palm
  steps 100 mm out from the side (bracing there would put its thumb into the top hand).
- opening: both index fingertips press down at the axis with a force set-point until the floor thickness is
  reached (height above the known wheel top), then move apart along x with a force set-point to widen the hole.
  The hands lean 0.25 rad to their own sides; the closest parts are the two fingertips, 3 mm apart.
- pulls: the left fingertips inside and the right knuckle outside close on the wall until the pinch force reaches
  F_pinch, then rise at speed v while the gap is regulated to keep the pinch force (PinchRise).
- rim: the right index pad presses the rim down with a force set-point.

The Shadow Hand forearm is a cylinder of about 74 mm radius that starts 53 mm behind the palm, much bulkier than a
human forearm. The poses use the wrist joints (WRJ1, WRJ2) and the approach directions so that no collision shape
of one hand (forearm included) enters the other hand or the wheel (separation.py checks it every frame).
"""

from __future__ import annotations

import numpy as np

from ..evaluation import metrics as M
from .phases_position import CURL, PARK_Z, TUCK, Placer, fingers, park_pose
from .phases_position import Planner as PositionPlanner
from .timeline import Admit, Call, Hold, Lin, PinchRise, PoseMove, press

X, Y, Z = np.eye(3)

POSES = {
    # palm on the side of the lump: fingers nearly straight, thumb in the palm plane (an abducted thumb crosses
    # over the top to the other hand), wrist extended so the forearm leans away from the other hand
    "side": {**fingers(("FF", "MF", "RF", "LF"), J3=0.05, J2=0.1, J1=0.1), "THJ4": 0.0, "WRJ1": -0.5},
    # palm flat on the top, wrist extended so the forearm rises behind the hand
    "top": {**fingers(("FF", "MF", "RF", "LF"), J3=0.05, J2=0.05, J1=0.0), "THJ4": 0.0, "WRJ1": -0.6},
    # index finger straight (its pad opens the clay), the others curled, thumb tucked
    # index finger straight, the wrist flexed 0.3 rad (with the 0.25 rad tilt this keeps the forearms apart)
    "open": {**fingers(("MF", "RF", "LF"), **CURL), **TUCK, "WRJ1": 0.3},
    "inner": {**fingers(("FF", "MF"), J3=0.0, J2=0.35, J1=0.45), **fingers(("RF", "LF"), **CURL), **TUCK},
    "knuckle": {**fingers(("FF",), J3=1.45, J2=1.5708, J1=0.9),
                **fingers(("MF", "RF", "LF"), J3=1.5708, J2=1.5708, J1=1.2),
                "THJ5": 0.5, "THJ4": 1.2, "THJ2": 0.5, "THJ1": 0.9},
    "rim": {**fingers(("MF", "RF", "LF"), **CURL), **TUCK, "WRJ1": -0.5},
}

# a travelling hand lifts, turns into its new posture where it is, moves over and lowers; the park height is 60 mm
# over the clay (instead of 20) so that a hand passing over the other one stays clear of it
PARK_MARGIN = 0.060
BAND = ["palm", "lfmetacarpal", "ffproximal", "mfproximal", "rfproximal", "lfproximal"]


def com_stable(ctx, seg, tol, turn, t_min):
    """done() for centring: the centre of mass of the clay the palms reach (above centre.com_z_min) within tol of
    the axis for one wheel turn."""
    now = ctx.t
    last = getattr(seg, "_t_last", now)
    seg._t_last = now
    if ctx.meas.get("com_off_body", 1.0) < tol:
        seg._ok = getattr(seg, "_ok", 0.0) + (now - last)
    else:
        seg._ok = 0.0
    return seg._ok >= turn and now - seg.t0 >= t_min


def runout_stable(ctx, seg, tol, turn, t_min):
    """done() for centring: the surface runout of the lump (10 to 40 mm high, episode.py) under tol for one wheel
    turn."""
    now = ctx.t
    last = getattr(seg, "_t_last", now)
    seg._t_last = now
    ro = ctx.meas.get("runout")
    if ro is not None and ro < tol:
        seg._ok = getattr(seg, "_ok", 0.0) + (now - last)
    else:
        seg._ok = 0.0
    return seg._ok >= turn and now - seg.t0 >= t_min


def ecc_stable(ctx, seg, tol, turn, t_min):
    """done() for centring: the runout of the part of the lump that turns with the wheel under tol. The first
    harmonic of the surface radius (metrics.first_harmonic, 5 to 40 mm high) is the sum of an offset fixed by the
    hands (their imprint) and an offset that turns with the clay. Over the last wheel turn, the turning part is the
    spread of the harmonic about its mean; its runout is twice the mean distance from the mean. The value is kept
    in ctx.meas["ecc"] for the log."""
    now = ctx.t
    c1 = ctx.meas.get("c1")
    buf = seg.__dict__.setdefault("_c1", [])
    if c1 is not None:
        buf.append((now, c1))
    while buf and buf[0][0] < now - turn:
        buf.pop(0)
    if len(buf) < 5 or buf[-1][0] - buf[0][0] < 0.9 * turn:
        return False
    v = np.array([c for _, c in buf])
    ecc = float(2 * np.abs(v - v.mean()).mean())
    ctx.meas["ecc"] = ecc
    return ecc < tol and now - seg.t0 >= t_min


class Planner(PositionPlanner):
    """Force-controlled phases for the Shadow Hands. Capsule tools fall back to the position planner."""

    def __init__(self, scene, cfg):
        super().__init__(scene, cfg)
        if not self.hands:
            return
        L, R = self.L, self.R
        hc = cfg["hands"]
        pitch = hc["centre_pitch"]
        fdc = np.array([0.0, -np.cos(pitch), -np.sin(pitch)])
        side = {**POSES["side"], "WRJ2": hc["centre_wrj2"], **hc.get("centre_thumb", {})}
        P = self.P
        # centre_tilt [rad] leans the top of each palm in over the lump, so the palm also presses the top edge where
        # the squeezed clay would rise (the palm normal points in and down by this angle)
        # The coning up of the knead has its own tilt (knead.tilt), so the last centring can keep upright palms.
        tilts = {"centre": hc.get("centre_tilt", 0.0), "knead": cfg.get("knead", {}).get("tilt", hc.get("centre_tilt", 0.0))}
        for key, tilt in tilts.items():
            for nm, h, sx in (("R", R, 1.0), ("L", L, -1.0)):
                n = np.array([sx * np.cos(tilt), 0.0, -np.sin(tilt)])
                fd = fdc - (fdc @ n) * n
                P[f"{key}_{nm}"] = Placer(h, h.orientation(fd / np.linalg.norm(fd), n, side), side)
        P["cone_R"] = Placer(R, R.orientation(cfg["hands"]["cone_fd"], -Z, POSES["top"]), POSES["top"])
        # coning with a side brace (cone.side_brace): the right palm holds the wall at -x with its fingers pointing
        # down, so its thumb (in the palm plane) lies sideways below the top instead of rising over it, and the left
        # palm presses the top with its fingers along +y, its thumb on the +x side, away from the brace
        P["brace_R"] = Placer(R, R.orientation(-Z, X, side), side)
        P["cone_L"] = Placer(L, L.orientation(-Y, -Z, POSES["top"]), POSES["top"])
        P["inner_L"] = Placer(L, L.orientation(-Z, -X, POSES["inner"]), POSES["inner"])
        P["knuckle_R"] = Placer(R, R.orientation(hc["knuckle_fd"], hc["knuckle_n"], POSES["knuckle"]),
                                POSES["knuckle"])
        P["rim_R"] = Placer(R, R.orientation([0, -np.cos(0.35), -np.sin(0.35)], [0, np.sin(0.35), -np.cos(0.35)],
                                             POSES["rim"]), POSES["rim"])

    # ------------------------------------------------------------ helpers
    def initial_poses(self):
        if not self.hands:
            return super().initial_poses()
        top = self.top
        pr, pl = self.P["centre_R"], self.P["centre_L"]
        return {"R": (np.array([-0.22, 0.10, top + PARK_Z]), pr.q, pr.j),
                "L": (np.array([0.22, 0.10, top + PARK_Z]), pl.q, pl.j)}

    def travel(self, targets, actors=("L", "R"), order=None):
        """Move hands to their targets above the clay: lift, move over, lower. `order` moves the hands one after
        the other (a list of actor tuples) so that their paths do not cross."""
        from .phases_position import via_park

        if order is None:
            return via_park(self.top, targets, drop=self.drop, margin=PARK_MARGIN, turn_first=True)
        segs, cache = [], {}

        def tg(c):
            if "t" not in cache:
                layout, now = c.layout, dict(c.pose)
                cache["t"] = targets(c)
                c.layout = layout
                c.pose.update(now)
            return cache["t"]

        def first(c):
            cache.clear()
            return {}

        segs.append(Call(first))
        for grp in order:
            segs += via_park(self.top, lambda c, g=grp: {a: tg(c)[a] for a in g}, drop=self.drop, margin=PARK_MARGIN,
                             turn_first=True)
        return segs

    def press_mean_g(self, dirs):
        """Measured pressing force averaged over finger groups (e.g. "R_ff"): dirs = {group: push direction}."""
        return lambda ctx: float(np.mean([press(ctx, g, d) for g, d in dirs.items()]))

    def press_mean(self, dirs):
        """Measured pressing force averaged over hands: dirs = {actor: direction the hand pushes the clay}."""
        return lambda ctx: float(np.mean([press(ctx, a, d) for a, d in dirs.items()]))

    # ------------------------------------------------------------ centring
    def _centre_layout(self, ctx, names=("R", "L"), r=None, key="centre"):
        c = self.cfg["centre"]
        if not hasattr(self, "_cl_cache"):
            self._cl_cache = {}
        for nm, sgn in (("R", -1.0), ("L", 1.0)):
            if nm not in names:
                continue
            pl = self.P[f"{key}_{nm}"]
            palm = key in ("centre", "knead")
            ck = nm if key == "centre" else (key, nm)
            if ck not in self._cl_cache:
                n = -sgn * X
                pos = np.zeros(3)
                pos[2] = self.top + c["z_bottom"] - pl.lowest(pos)
                links = BAND if palm else BAND + [f + s for f in ("ff", "mf", "rf", "lf")
                                                               for s in ("middle", "distal")]
                P = pl.h.points(pl.q, pl.j, links, pos)
                P = P[P[:, 2] < self.top + self.cfg["clay"]["height"] - 0.005]
                h_ = P @ n
                band = P[h_ > h_.max() - 0.0015]
                pos[0] -= band[:, 0].mean()
                pos[1] -= band[:, 1].mean()
                self._cl_cache[ck] = pos
            pos = self._cl_cache[ck].copy()
            pos[0] += sgn * (ctx.s["r"] if r is None else r)
            if palm:  # opposite tangential shifts keep tilted palms' thumbs apart over the lump
                split = c.get("y_split", 0.0) if key == "centre" else self.cfg["knead"].get("y_split", c.get("y_split", 0.0))
                pos[1] -= sgn * split
            ctx.pose[nm] = pl.pose(pos)

    def centre(self):
        if not self.hands:
            return super().centre()
        c = self.cfg["centre"]
        self._cl_cache = {}
        R0 = self.cfg["clay"]["radius"] + abs(self.cfg["clay"]["offset"])
        turn = 60.0 / self.cfg["wheel"]["rpm"]

        def first(ctx):
            ctx.s = {"r": R0 + 0.015}
            self._centre_layout(ctx)
            return {k: ctx.pose[k] for k in ("L", "R")}

        def setup(ctx):
            ctx.set_phase("centre")
            ctx.layout = self._centre_layout

        meas0 = self.press_mean({"R": X, "L": -X})
        w = 2 * np.pi * self.cfg["wheel"]["rpm"] / 60.0
        lag = self.cfg["sensor"]["tau"]
        self._centre_rec = []

        def meas(ctx):
            # palm forces against the clay angle under each palm (left at azimuth 0, right at pi), lag removed:
            # the heavy side presses harder as it passes, so the first harmonic points to it (used by nudge)
            th = ctx.theta - w * lag
            self._centre_rec.append((th, press(ctx, "L", -X), press(ctx, "R", X)))
            return meas0(ctx)

        segs = [Call(lambda ctx: ctx.set_phase("spin")), Hold(0.6), Call(lambda ctx: setattr(ctx, "layout", None))]
        after_cone = "knead" in self.cfg["sequence"]  # the hands come from a coning down (see _cone_up)
        segs += self.travel(first, order=[("R",), ("L",)] if after_cone else None)
        segs += [Call(setup), Call(lambda ctx: ctx.mark("centre_start")), Lin({"r": R0 + 0.001}, dur=1.0),
                 Admit("r", meas, c["force"], c["gain"], c["vmax"], sign=-1.0, lo=c["r_min"], hi=R0 + 0.02,
                       done=(lambda ctx, s: ecc_stable(ctx, s, c["runout_tol"], turn, c["t_min"]))
                       if c.get("stop", "runout") == "ecc" else
                       (lambda ctx, s: runout_stable(ctx, s, c["runout_tol"], turn, c["t_min"]))
                       if c.get("stop", "runout") == "runout" else
                       (lambda ctx, s: com_stable(ctx, s, c["com_tol"], turn, c["t_min"])), t_max=c["t_max"],
                       name="centre", tau=c["tau_turns"] * turn),
                 Lin(lambda ctx: {"r": ctx.s["r"] + c["release"]}, speed=c["release_speed"]),
                 Call(lambda ctx: setattr(self, "_r_centred", ctx.s["r"])), Call(lambda ctx: ctx.mark("centred"))]
        return segs

    # ------------------------------------------------------------ nudge: wheel stopped, palm pushes the heavy side
    def nudge(self):
        """Tested and not used in the results (LOG 12-21): it moves the whole lump about 0.5 mm, which the later
        turning phases undo, and leaves the top crest in place. The potter's correction of an off-centre lump: the wheel is slowed to a stop (pedal), the palm on the
        heavy side is pushed toward the axis by nudge.depth, then the wheel turns again. While the wheel turns, a
        lab-fixed hand presses every azimuth alike over a turn; only with the wheel stopped can it push one side.
        The heavy side comes from the first harmonic of the centring palm forces against the clay angle
        (nudge.oracle uses the true centre of mass instead, for measuring the push alone)."""
        from scipy.spatial.transform import Rotation

        c = self.cfg["nudge"]
        pedal = self.cfg["wheel"].get("pedal_s", 0.5)
        st = {}

        def aim(ctx):
            if c.get("oracle"):
                q = ctx.qa
                d = q[:, :2].mean(0)
                alpha = float(np.arctan2(d[1], d[0]))
            else:
                a = np.array(self._centre_rec)
                z1 = np.sum(a[:, 1] * np.exp(-1j * a[:, 0])) + np.sum(a[:, 2] * np.exp(1j * (np.pi - a[:, 0])))
                alpha = float(np.angle(z1)) + ctx.theta  # clay angle of the heavy side, turned to the world now
                alpha = float(np.angle(np.exp(1j * alpha)))
            nm = "R" if np.cos(alpha) < 0 else "L"
            home = np.pi if nm == "R" else 0.0
            st.update(nm=nm, other="L" if nm == "R" else "R", beta=alpha - home, alpha=alpha,
                      r0=getattr(self, "_r_centred", None) or 0.040)
            ctx.events.append((round(ctx.t, 3), f"nudge {nm} at {np.degrees(alpha):.0f} deg"))

        def lay(ctx):
            nm = st["nm"]
            self._centre_layout(ctx, (nm,), ctx.s["r"])
            p, q, j = ctx.pose[nm]
            Rz = Rotation.from_euler("z", ctx.s["b"])
            ctx.pose[nm] = (Rz.apply(p) + np.array([0.0, 0.0, c.get("dz", 0.0)]), (Rz * Rotation.from_quat(q)).as_quat(), j)

        def other_out(ctx):
            o = st["other"]
            p, q, j = ctx.pose[o]
            st["other_pose"] = (p.copy(), q, j)
            # out and well up: the pushing hand's forearm runs along the tangent and sweeps over the other side
            out = np.array([0.05 if o == "L" else -0.05, 0.0, 0.20])
            return {o: (p + out, q, j)}

        def go(ctx):
            ctx.s = {"r": st["r0"] + 0.02, "b": 0.0}
            ctx.layout = lay

        segs = [Call(lambda ctx: ctx.set_phase("nudge")), Call(lambda ctx: setattr(ctx, "layout", None)),
                Call(lambda ctx: setattr(ctx, "wheel_target", 0.0)), Hold(pedal + 0.4), Call(aim),
                PoseMove(other_out, 0.5), Call(go),
                Lin(lambda ctx: {"r": st["r0"] + 0.02}, dur=0.3),
                Lin(lambda ctx: {"b": st["beta"]}, dur=0.8),
                Lin(lambda ctx: {"r": st["r0"]}, dur=0.5),
                Lin(lambda ctx: {"r": st["r0"] - c["depth"]}, speed=c["speed"]),
                Hold(c["hold"]),
                Lin(lambda ctx: {"r": st["r0"] + 0.02}, dur=0.5),
                Lin(lambda ctx: {"b": 0.0}, dur=0.8),
                Call(lambda ctx: setattr(ctx, "layout", None)),
                PoseMove(lambda ctx: {st["other"]: st["other_pose"]}, 0.5),
                Call(lambda ctx: setattr(ctx, "wheel_target", 1.0)), Hold(pedal + 0.6),
                Call(lambda ctx: ctx.mark("nudged"))]
        return segs

    # ------------------------------------------------------------ coning up and down before centring (knead)
    def knead(self):
        """Potters cone the lump up into a tall cone and press it down again, two or three times, before the last
        centring. Coning up here is the centring squeeze closed to knead.r_up (the lump rises into a column) and
        held there for knead.hold_turns; coning down is the cone phase pressed to knead.height. The phases are
        logged as centre and cone, so the wrist sensors read them as palm phases."""
        if not self.hands:
            return []
        k = self.cfg["knead"]
        segs = []
        for i in range(k["cycles"]):
            segs += self._cone_up(k, i)
            segs += self.cone(height=k["height"], mark=f"knead_down{i}", force=k["force"], t_max=k["t_max"])
        return segs

    def _cone_up(self, k, i):
        c = self.cfg["centre"]
        self._cl_cache = {}
        R0 = self.cfg["clay"]["radius"] + abs(self.cfg["clay"]["offset"])
        turn = 60.0 / self.cfg["wheel"]["rpm"]

        def body_r(ctx):  # outer radius of the lump (98th percentile, 5 to 35 mm high)
            q = ctx.qa
            z = q[:, 2] - self.top
            r = np.hypot(q[:, 0], q[:, 1])
            return float(np.percentile(r[(z > 0.005) & (z < 0.035) & (r < M.R_MAX)], 98))

        def first(ctx):
            self._cl_cache = {}
            ctx.s = {"r": max(R0, body_r(ctx)) + 0.015}
            self._centre_layout(ctx, key="knead")
            return {nm: ctx.pose[nm] for nm in ("L", "R")}

        def setup(ctx):
            ctx.set_phase("centre")
            ctx.layout = lambda ctx: self._centre_layout(ctx, key="knead")

        meas = self.press_mean({"R": X, "L": -X})
        segs = [Call(lambda ctx: setattr(ctx, "layout", None))]
        # after a coning down the right palm is over the top and the left is out at +x: moving both at once ran
        # the left thumb through the right fingers (medium_knead, 12-18), so the right hand goes first
        segs += self.travel(first, order=[("R",), ("L",)] if i > 0 else None)
        segs += [Call(setup), Lin(lambda ctx: {"r": body_r(ctx) + 0.001}, dur=1.0),
                 Admit("r", meas, c["force"], c["gain"], c["vmax"], sign=-1.0, lo=k["r_up"], hi=R0 + 0.03,
                       done=lambda ctx, s: s.at_bound > k["hold_turns"] * turn, t_max=k["t_up"],
                       name="knead_up", tau=c["tau_turns"] * turn),
                 # both palms back off together, far enough that neither still touches the column when the left
                 # hand moves out (a 3 mm release left the right palm pressing at 5 N and pushed the column over,
                 # medium_knead2, 12-19), then the column turns free for a moment before the top press
                 Lin(lambda ctx: {"r": ctx.s["r"] + k.get("release", c["release"])}, speed=c["release_speed"]),
                 Hold(k.get("settle", 0.0)),
                 Call(lambda ctx: ctx.mark(f"knead_up{i}")), Call(lambda ctx: setattr(ctx, "layout", None))]
        return segs

    # ------------------------------------------------------------ sealing the foot (right fingertip at the wheel)
    def seal(self):
        """Potters press the foot of the centred lump onto the wheel head with a finger edge, so no clay is left
        spread under the hands. The palms stay seal.z_palm above the wheel and push the lowest layer out into a
        skirt. Here the right index fingertip, leaning as in the opening (its tip toward +x), runs just above the
        wheel at -x and moves inward with a force set-point until it reaches the radius of the body above the foot.
        The turning wheel brings the whole foot past it."""
        if not self.hands:
            return []
        c = self.cfg["seal"]
        a = self.cfg["open"]["tilt"]
        top = self.top
        fd = np.array([np.sin(a), 0.0, -np.cos(a)])
        n = -X - (-X @ fd) * fd
        pl = Placer(self.R, self.R.orientation(fd, n / np.linalg.norm(n), POSES["open"]), POSES["open"])
        tips = ["ffdistal"]
        base = pl.anchor([(tips, -Z, 0, 0.0), (tips, -Z, 1, 0.0), (tips, -Z, 2, top)])
        lead = float((pl.h.points(pl.q, pl.j, tips) + base)[:, 0].max())  # the tip surface that leads toward +x
        lim = {}

        def radii(ctx):
            q = ctx.qa
            z = q[:, 2] - top
            r = np.hypot(q[:, 0], q[:, 1])
            ok = r < M.R_MAX
            foot = float(np.percentile(r[ok & (z < 0.004)], 99))
            body = float(np.percentile(r[ok & (z > 0.006) & (z < 0.015)], 98))
            return foot, body

        def layout(ctx):
            pos = base.copy()
            pos[0] += -ctx.s["rs"] - lead
            pos[2] += c["z_tip"]
            ctx.pose["R"] = pl.pose(pos)

        def first(ctx):
            foot, body = radii(ctx)
            lim["lo"] = body - c["into_body"]
            ctx.s = {"rs": foot + c["standoff"]}
            layout(ctx)
            return {"R": ctx.pose["R"]}

        def held(ctx, seg):
            return seg.at_bound > c["hold"]

        segs = [Call(lambda ctx: ctx.set_phase("seal")), Call(lambda ctx: setattr(ctx, "layout", None))]
        segs += self.travel(first, order=[("R",)])
        segs += [Call(lambda ctx: setattr(ctx, "layout", layout)),
                 Admit("rs", lambda ctx: press(ctx, "R_ff", X), c["force"], c["gain"], c["vmax"], sign=-1.0,
                       lo=lambda ctx: lim["lo"], done=held, t_max=c["t_max"], name="seal"),
                 Lin(lambda ctx: {"rs": ctx.s["rs"] + 0.015}, speed=0.02),
                 Call(lambda ctx: setattr(ctx, "layout", None)), Call(lambda ctx: ctx.mark("sealed"))]
        return segs

    # ------------------------------------------------------------ coning down (right palm on top, left braces)
    def _cone_layout(self, ctx):
        pos = self._cone_base.copy()
        pos[2] += ctx.s["h"]
        if "rb" in ctx.s:
            # side brace: the right palm holds the wall at -x (radius rb, fingers down) and the left palm presses
            # the top, moved toward +x away from the brace (the turning top still passes under it)
            c = self.cfg["cone"]
            pos[0] += c["top_x"]
            # the hands are offset in y in opposite directions so that the two thumbs do not meet above the lump
            pos[1] += c["top_y"]
            ctx.pose["L"] = self.P["cone_L"].pose(pos)
            self._centre_layout(ctx, ("R",), ctx.s["rb"], key="brace")
            p, q, j = ctx.pose["R"]
            ctx.pose["R"] = (p + np.array([0.0, c["brace_y"], 0.0]), q, j)
        else:
            ctx.pose["R"] = self.P["cone_R"].pose(pos)

    def cone(self, height=None, mark="coned", force=None, t_max=None):
        if not self.hands:
            return super().cone()
        c = self.cfg["cone"]
        floor = c["height"] if height is None else height
        F_top = c["force"] if force is None else force
        t_top = c["t_max"] if t_max is None else t_max
        side = c.get("side_brace", False)
        top_hand = "L" if side else "R"
        pl = self.P[f"cone_{top_hand}"]
        self._cone_base = pl.anchor([(["palm"], -Z, 0, 0.0), (["palm"], -Z, 1, 0.0), (["palm"], -Z, 2, self.top)])

        def body_r(ctx):  # outer radius of the body (98th percentile, 5 to 35 mm high)
            q = ctx.qa
            z = q[:, 2] - self.top
            r = np.hypot(q[:, 0], q[:, 1])
            return float(np.percentile(r[(z > 0.005) & (z < 0.035) & (r < M.R_MAX)], 98))

        def first(ctx):
            ctx.s = {"h": ctx.meas["rim_z"] - self.top + 0.004}
            if side:  # where centring left the palms (or just outside the body when started from a snapshot)
                ctx.s["rb"] = getattr(self, "_r_centred", None) or body_r(ctx) + 0.003
            self._cone_layout(ctx)
            return {k: ctx.pose[k] for k in (("L", "R") if side else ("R",))}

        def at_floor(ctx, seg):
            return seg.at_bound > 0.3

        def l_out(ctx):  # the left palm moves out from the side so the top hand has room
            p, q, j = ctx.pose["L"]
            return {"L": (p + np.array([c["l_clear"], 0.0, 0.0]), q, j)}

        segs = [Call(lambda ctx: ctx.set_phase("cone")), Call(lambda ctx: setattr(ctx, "layout", None))]
        if not side:
            segs.append(PoseMove(l_out, 0.5))
        segs += self.travel(first, order=[("R",), ("L",)] if side else [("R",)])
        segs += [Call(lambda ctx: setattr(ctx, "layout", self._cone_layout))]
        if side:  # the last coning of potters: one palm on the side holds the wall while the other presses the top
            segs.append(Lin(lambda ctx: {"rb": body_r(ctx)}, dur=0.5))
        segs += [
                 Admit("h", lambda ctx: press(ctx, top_hand, -Z), F_top, c["gain"], c["vmax"], sign=-1.0,
                       lo=floor, done=at_floor, t_max=t_top, name="cone"),
                 Lin(lambda ctx: {"h": ctx.s["h"] + 0.015, **({"rb": ctx.s["rb"] + 0.015} if side else {})}, dur=0.6),
                 Call(lambda ctx: ctx.mark(mark))]
        return segs

    # ------------------------------------------------------------ opening (both index fingertips, symmetric)
    def _open_layout(self, ctx):
        brace = "rb" in ctx.s
        for nm, sgn in (("R", -1.0), ("L", 1.0)):
            if brace and nm == "L":
                # the left palm stands level against the outside wall at +x, held at radius rb (the centring pose)
                self._centre_layout(ctx, ("L",), ctx.s["rb"])
                continue
            pos = self._open_base[nm].copy()
            # with the brace the right fingertip widens toward +x, the side of the brace and of its own fingertip
            pos[0] += (-sgn if brace else sgn) * ctx.s["u"]
            pos[1] += ctx.s.get("y" + nm, 0.0)
            pos[2] += ctx.s.get("h" + nm, ctx.s["z"])  # a waiting hand holds its own height h<name>
            ctx.pose[nm] = self.P[f"open_{nm}"].pose(pos)

    def open(self):
        """Both index fingertips press down at the axis, 2 e apart in y, the hands tilted by open.tilt to their own
        side (right at -x, left at +x) so the hands stay apart. Then the fingertips move apart along x to widen the
        hole. One fingertip widening alone pushed the lump 8 mm off centre (fast run); two opposite fingertips
        cancel the side loads. The controllers read the index fingers alone: the rest of the hand stays above the
        clay, and the curled fingers would otherwise count as resistance of the hole wall."""
        if not self.hands:
            return super().open()
        c = self.cfg["open"]
        tips = ["ffdistal"]
        a = c["tilt"]
        self._open_base = {}
        r_tip = 0.0
        for nm, sgn in (("R", -1.0), ("L", 1.0)):
            h = self.R if nm == "R" else self.L
            fd = np.array([-sgn * np.sin(a), 0.0, -np.cos(a)])  # fingers point down and toward the axis
            n = sgn * X - (sgn * X @ fd) * fd  # the pad faces out, toward the hand's own side
            pl = Placer(h, h.orientation(fd, n / np.linalg.norm(n), POSES["open"]), POSES["open"])
            self.P[f"open_{nm}"] = pl
            base = pl.anchor([(tips, -Z, 0, 0.0), (tips, -Z, 1, 0.0), (tips, -Z, 2, self.top)])
            base[1] -= sgn * c["e_hands"]  # the fingertips pass each other in y
            self._open_base[nm] = base
            P = pl.h.points(pl.q, pl.j, tips) + base
            r_tip = max(r_tip, float(np.abs(P[:, 0]).max()))
        u_max = max(0.0, c["r_hole"] - r_tip)

        one = c.get("plunge", "both") == "right"
        brace = bool(c.get("brace", False))
        top = self.top

        def outer_r(ctx):
            # outer radius of the lump over the brace band (98th percentile of the particle radius)
            q = ctx.qa
            z = q[:, 2] - top
            r = np.hypot(q[:, 0], q[:, 1])
            sel = (z > c["brace_z"][0]) & (z < c["brace_z"][1]) & (r < M.R_MAX)
            return float(np.percentile(r[sel], 98))

        def first(ctx):
            ctx.s = {"u": 0.0, "z": ctx.meas["rim_z"] - self.top + 0.003}
            if brace:  # the right fingertip goes down on the axis; the left palm waits outside the wall at +x
                ctx.s.update({"yR": -c["e_hands"], "rb": outer_r(ctx) + c["brace_standoff"]})
            elif one:  # the right fingertip goes down on the axis alone; the left keeps its place relative to it in y
                # and waits above the clay
                ctx.s.update({"yR": -c["e_hands"], "yL": -c["e_hands"], "hL": ctx.s["z"] + c["wait_h"]})
            self._open_layout(ctx)
            return {"R": ctx.pose["R"], "L": ctx.pose["L"]}

        def bound(ctx, seg):
            return seg.at_bound > c["hold"]

        down = self.press_mean_g({"R_ff": -Z} if (one or brace) else {"R_ff": -Z, "L_ff": -Z})
        out = self.press_mean_g({"R_ff": X} if brace else {"R_ff": -X, "L_ff": X})
        vw = c["brace_vmax"] if brace else c["widen_vmax"]
        base = {}
        # the left hand first backs off along +x. With the brace it goes further (0.40 m): the right hand turns from
        # the cone posture at its park height and its fingers swing out to x = 0.185 m (dry run: -17 mm with the
        # left hand where the cone left it, -2 mm at 0.30 m)
        xL = 0.40 if brace else 0.30
        segs = [Call(lambda ctx: ctx.set_phase("open")), Call(lambda ctx: setattr(ctx, "layout", None)),
                PoseMove(lambda ctx: {"L": (np.array([xL, *ctx.pose["L"][0][1:]]), *ctx.pose["L"][1:])}, 0.6)]
        if not brace:
            segs += [
                # then it slides in y to the line of its opening target, so that its later approach is a straight
                # move along -x that does not sweep past the right forearm
                PoseMove(lambda ctx: {"L": (np.array([0.30, self._open_base["L"][1], ctx.pose["L"][0][2]]),
                                            *ctx.pose["L"][1:])}, 0.6)]
        # both hands come down together: each fingertip reaches the axis from its own side, and neither passes
        # over the other hand (one after the other, the second fingertip crossed the first hand). With the brace the
        # right hand goes first: moving together, the left forearm swept through the right index finger (-39 mm)
        segs += self.travel(first, order=[("R",), ("L",)] if brace else None)
        segs += [Call(lambda ctx: setattr(ctx, "layout", self._open_layout)),
                 Admit("z", down, c["force"], c["gain"], c["vmax"], sign=-1.0, lo=c["floor"], done=bound,
                       t_max=c["t_max"], name="open_down")]
        if brace:
            # at the floor the left palm closes on the outside wall and is held there by position; it only reports
            # its force. The clay pushed out by the fingertip cannot climb past it and fold over the outside
            segs += [Lin(lambda ctx: {"rb": outer_r(ctx) - c["brace_squeeze"]}, speed=c["brace_speed"])]
        elif one:
            # at the floor the right fingertip slides to its own line, then the left one comes down beside it
            segs += [Lin({"yR": 0.0}, speed=c["widen_vmax"]), Lin({"yL": 0.0}, speed=c["widen_vmax"]),
                     Lin(lambda ctx: {"hL": ctx.meas["rim_z"] - self.top + 0.003}, speed=0.02),
                     Lin(lambda ctx: {"hL": ctx.s["z"]}, speed=c["speed"]), Call(lambda ctx: ctx.s.pop("hL"))]
        segs += [
                 # at the floor each fingertip already feels a sideways drag of the spinning clay (a finger is not
                 # round about the axis). The widening set-point is a rise of widen_force over the outward force
                 # measured when the widening starts
                 Call(lambda ctx: base.__setitem__("F0", out(ctx))),
                 # with the brace the start force is negative (the brace pushes the lump onto the fingertip), so
                 # the rise counts from zero at most
                 Admit("u", out, lambda ctx: (max(base["F0"], 0.0) if brace else base["F0"]) + c["widen_force"],
                       c["gain"], vw, sign=1.0,
                       lo=0.0, hi=u_max, done=bound, t_max=c["brace_t_max"] if brace else c["widen_t_max"],
                       name="open_widen"),
                 Hold(0.3),
                 Lin(lambda ctx: {"z": ctx.meas["rim_z"] - self.top + 0.015}, speed=0.02)]
        if brace:
            segs += [Lin(lambda ctx: {"rb": ctx.s["rb"] + 0.015}, speed=0.02)]
        segs += [Call(lambda ctx: ctx.mark("opened"))]
        return segs

    # ------------------------------------------------------------ finishing: rim trim and base trim
    def finish(self, rim_trim=None, base_trim=None, mark="pre_finish"):
        """Finishing tools after the last rim press, as potters use them: a needle held level through the wall cuts
        the uneven top while the wheel turns, and a rib at the wheel surface removes the skirt outside the foot.
        The tools are modelled as cuts, not colliders: each frame, the clay passing the tool's fixed angle (needle
        at +x, rib at -x) is removed above the cut height (needle) or outside the foot near the wheel (rib).
        The cut height is the lowest rendered rim sector minus rim_below (metrics.rim_profile)."""
        c = dict(self.cfg["finish"])
        if rim_trim is not None:
            c["rim_trim"] = rim_trim
        if base_trim is not None:
            c["base_trim"] = base_trim
        top = self.top
        turn = 60.0 / self.cfg["wheel"]["rpm"]
        sp = self.cfg["clay"]["spacing"]
        st = {}

        def passing(ctx, q, angle):
            dth = ctx.theta - st.get("theta", ctx.theta)
            a = (np.arctan2(q[:, 1], q[:, 0]) - angle + np.pi) % (2 * np.pi) - np.pi
            return (a > -0.03) & (a < dth + 0.03)

        def start_rim(ctx):
            ctx.set_phase("trim_rim")
            ctx.mark(mark)
            rp = M.rim_profile(ctx.qa, top, sp)
            st["z_cut"] = top + (rp["rim_min_mm"] * 1e-3 - c["rim_below"])
            st["theta"] = ctx.theta
            ctx.events.append((round(ctx.t, 3), f"rim cut at {(st['z_cut'] - top) * 1e3:.1f} mm"))

            def cut(ctx, q):
                r = np.hypot(q[:, 0], q[:, 1])
                m = passing(ctx, q, 0.0) & (q[:, 2] > st["z_cut"]) & (r < M.R_MAX)
                st["theta"] = ctx.theta
                return m
            ctx.cut = cut

        def start_base(ctx):
            ctx.set_phase("trim_base")
            _, out = M.wall_profile(ctx.qa, top)
            band = (M.ZC > 0.010) & (M.ZC < 0.018) & np.isfinite(out)
            st["r_foot"] = float(np.nanmean(out[band])) + c["base_margin"] if band.any() else 0.05
            st["theta"] = ctx.theta
            ctx.events.append((round(ctx.t, 3), f"base trim outside {st['r_foot'] * 1e3:.1f} mm"))

            def cut(ctx, q):
                r = np.hypot(q[:, 0], q[:, 1])
                m = passing(ctx, q, np.pi) & (q[:, 2] < top + c["base_h"]) & (r > st["r_foot"]) & (q[:, 2] > top - 0.01)
                st["theta"] = ctx.theta
                return m
            ctx.cut = cut

        segs = []
        if c["rim_trim"]:
            segs += [Call(start_rim), Hold(c["revs"] * turn), Call(lambda ctx: setattr(ctx, "cut", None))]
        if c["base_trim"]:
            if not c["rim_trim"]:
                segs.append(Call(lambda ctx: ctx.mark(mark)))
            segs += [Call(start_base), Hold(c["revs"] * turn), Call(lambda ctx: setattr(ctx, "cut", None))]
        return segs

    # ------------------------------------------------------------ wall pull
    def _sync_gap(self, c, gmin_mm):
        """Gap change synchronised with the wheel, from the heavy side found by the previous rim press; phi is the
        clay angle under the hands (-theta). sync_mode "widen": + sync_gap_mm * max(0, cos(phi - phi_heavy)), the
        heavy side keeps a thicker wall so its extra clay does not go into height, the light side keeps the floor.
        "sym": + sync_frac * gap floor * cos(phi - phi_heavy), wider on the heavy side and narrower on the light side
        by the same amount, so the mean gap (wall thickness and pot height) is kept. 0 until a rim press has measured
        the side."""
        mode = c.get("sync_mode", "widen")
        if mode == "sym":
            amp = c["sync_frac"] * gmin_mm * 1e-3
            shape = lambda x: x  # noqa: E731
        else:
            amp = c["sync_gap_mm"] * 1e-3
            shape = lambda x: max(0.0, x)  # noqa: E731
        if amp <= 0:
            return None

        def sync(ctx):  # read at run time: the segments are planned before the rim press measures the side
            h = getattr(self, "heavy", None)
            return 0.0 if h is None else amp * shape(float(np.cos(-ctx.theta - h[0])))
        return sync

    def pull(self):
        if not self.hands:
            return super().pull()
        c = self.cfg["pull"]
        i = self.pull_i
        self.pull_i += 1
        Fp = c["force_n"][min(i, len(c["force_n"]) - 1)]
        gm = np.atleast_1d(c["gap_min_mm"])  # one gap floor per pull (the last repeats), narrowing as the wall thins
        gmin = float(gm[min(i, len(gm) - 1)])
        top = self.top
        floor = self._floor()
        pL, pR = self.P["inner_L"], self.P["knuckle_R"]
        padsL = ["ffdistal", "mfdistal"]
        self._solveL, self._yL = pL.radial_table(padsL, "max", -X)
        self._zL = -pL.h.feature(pL.q, pL.j, padsL, -X)[2]
        if c.get("outer", "fist") == "pads":
            # the outer hand mirrors the inner one: index and middle finger pads on the wall, the other fingers
            # curled. The fingers lean outer_lean [rad] along the wheel tangent so the forearm clears the inner
            # hand, and the hand is shifted outer_y along the tangent so the thumbs clear the curled fingers. The
            # one gap between the two pads runs along the fingers. The fist's knuckles are separate bodies 4 mm
            # apart in height; clay entered those gaps and the rising fist carried the whole pot up at 14 N.
            # The fingertips must trail the turning clay (outer_lean < 0 with the wheel turning counter-clockwise)
            a = c["outer_lean"]
            pR = Placer(self.R, self.R.orientation(np.array([0.0, np.sin(a), -np.cos(a)]), X, POSES["inner"]),
                        POSES["inner"])
            padsR = ["ffdistal", "mfdistal"]
            self._solveR, self._yR = pR.radial_table(padsR, "min", X)
            self._yR += c["outer_y"]
            self._zR = -pR.h.feature(pR.q, pR.j, padsR, X)[2]
        else:
            # the outer fist stands on its side (palm vertical): its face, the middle phalanges of all four fingers,
            # meets the wall; a fist with the palm down reaches 20 to 45 mm below its knuckle and into the wheel
            knR = [f"{f}{b}" for f in ("ff", "mf", "rf", "lf") for b in ("proximal", "middle")]
            self._solveR, self._yR = pR.radial_table(knR, "min", X)
            # height: the index finger, the lowest finger of the fist on its side, is the reference contact
            self._zR = -pR.h.feature(pR.q, pR.j, ["ffproximal", "ffmiddle"], X)[2]
        self._outer_R = pR
        layout = self._pull_layout_hands
        z0 = top + floor + 0.009 + 0.0015  # pad centre: finger radius 9 mm above the floor
        state = {}

        def first(ctx):
            # wall surfaces from the radius percentiles above the floor; the fingers come down 3 mm clear of both
            # surfaces and of the narrowest part of the hole (r > 10 mm ignores a thin leftover pillar at the axis)
            r = np.hypot(ctx.qa[:, 0], ctx.qa[:, 1])
            z = ctx.qa[:, 2] - top
            lo, ri_min = (z > floor + 0.004) & (z < floor + 0.024) & (r > 0.010) & (r < M.R_MAX), M.R_MAX
            ri, ro = np.percentile(r[lo], 2), np.percentile(r[lo], 98)
            for zb in np.arange(floor + 0.004, ctx.meas["rim_z"] - top - 0.003, 0.004):
                sel = (z > zb) & (z < zb + 0.004) & (r > 0.010) & (r < M.R_MAX)
                if sel.sum() > 30:
                    ri_min = min(ri_min, np.percentile(r[sel], 5))
            mid = 0.5 * (ri + ro)
            g = 2 * max(mid - ri_min, ro - mid) + 0.006
            state["open_gap"] = g
            ctx.s = {"gap": g, "z": z0, "mid": mid}
            layout(ctx)
            return {"L": ctx.pose["L"], "R": ctx.pose["R"]}

        def start_pull(ctx):
            ctx.set_phase(f"pull{i + 1}")
            ctx.layout = layout
            ctx.start_twist()

        pr = PinchRise(self.press_mean({"L": -X, "R": X}), Fp, c["rise"], top + c["rise_top"], c["gain"],
                       c["gap_vmax"], c["close_speed"], gmin * 1e-3, c["gap_max_mm"] * 1e-3,
                       c["release_zone"], c["release_frac"], c["taper"], c["t_close"], name=f"pull{i + 1}",
                       pair=lambda ctx: (press(ctx, "L", -X), press(ctx, "R", X)), mid_gain=c["mid_gain"],
                       mid_vmax=c["mid_vmax"], close_vmax=c["gap_close_vmax"], gap_mode=c["control"] == "gap",
                       touch_n=c["touch_n"], force_max=c["force_max_n"], lost_s=c["lost_s"], back_off=c["back_off"],
                       release_open=c["release_open"], slow_zone=c["slow_zone"], slow_rise=c["slow_rise"],
                       sync=self._sync_gap(c, gmin), sync_vmax=c["sync_vmax"])
        segs = [Call(lambda ctx: ctx.set_phase(f"pull{i + 1}")), Call(lambda ctx: setattr(ctx, "layout", None))]
        segs += self.travel(first, order=[tuple(a) for a in self.cfg["hands"]["pull_order"]])
        segs += [Call(start_pull), pr, Call(lambda ctx: ctx.end_twist(f"pull{i + 1}")),
                 Lin(lambda ctx: {"gap": state["open_gap"]}, dur=0.4), Call(lambda ctx: setattr(ctx, "layout", None))]
        # leave in the reverse order: the outer hand steps out first, then both rise
        segs += [PoseMove(lambda ctx: {"R": (ctx.pose["R"][0] + np.array([-0.03, 0.0, 0.0]), *ctx.pose["R"][1:])}, 0.4),
                 PoseMove(lambda ctx: {a: park_pose(ctx.pose[a], top) for a in ("L", "R")}, 0.8),
                 # the left hand moves aside to its start corner, so the right hand can travel at the park height
                 # in the rim press and the next pull without meeting it
                 PoseMove(lambda ctx: {"L": (np.array([0.22, 0.10, ctx.pose["L"][0][2]]), *ctx.pose["L"][1:])}, 0.6),
                 Call(lambda ctx: ctx.mark(f"after{i + 1}"))]
        return segs

    # ------------------------------------------------------------ rim compression
    def rim(self):
        if not self.hands:
            return super().rim()
        c = self.cfg["rim"]
        segs = super().rim()
        top = self.top
        # replace the scripted press (Lin + Hold) by a press with a force set-point and a depth limit
        seq = self.cfg["sequence"]
        at = [j for j, p in enumerate(seq) if p == "rim"][self.rim_i - 1]
        if at > 0 and seq[at - 1] == "open":
            # straight after the opening both fingertips are still in the hole. Both hands rise to the park height
            # and the left hand moves out to +x, clear of the path on which the right hand turns from the opening
            # posture to the rim posture (the dry run, an unpublished development script, gives the clearance)
            segs = segs[:2] + [PoseMove(lambda ctx: {a: park_pose(ctx.pose[a], top) for a in ("L", "R")}, 0.8),
                               PoseMove(lambda ctx: {"L": (np.array([0.32, -0.05, ctx.pose["L"][0][2]]),
                                                           *ctx.pose["L"][1:])}, 0.6)] + segs[2:]
        k = next(j for j, s in enumerate(segs) if isinstance(s, Lin))

        lim = {}

        lv = c.get("level")
        n_rim = sum(1 for p in self.cfg["sequence"] if p == "rim")
        if lv is True or (lv == "last" and self.rim_i == n_rim):  # rim_i counts this press (super().rim() raised it)
            # levelling: the finger pads go down to the lowest rim sector and stay there for level_turns wheel
            # turns after level_descend_s of descent, so the high side of the rim passes under them and is pressed down. The force set-point is
            # only a cap (level_force); the depth limit sets the height
            sp = self.cfg["clay"]["spacing"]

            def set_lo(ctx):
                rp = M.rim_profile(ctx.qa, top, sp)
                lim["lo"] = top + rp["rim_min_mm"] * 1e-3 - c["level_below"]
                ctx.events.append((round(ctx.t, 3), f"rim level at {rp['rim_min_mm'] - c['level_below'] * 1e3:.1f} mm"
                                   f" (p2p {rp['rim_p2p_mm']:.1f} mm)"))

            turn = 60.0 / self.cfg["wheel"]["rpm"]
            ad = Admit("rz", lambda ctx: press(ctx, "R", -Z), c["level_force"], c["gain"], c["vmax"], sign=-1.0,
                       lo=lambda ctx: lim["lo"], t_max=c["level_descend_s"] + c["level_turns"] * turn,
                       name=f"rim{self.rim_i}")
            return segs[:k] + [Call(set_lo), ad] + segs[k + 2:]

        def set_lo(ctx):
            lim["lo"] = top + M.rim_height_median(ctx.qa, top) - c["max_press"]

        # the rim finger's force against the clay angle under it: the high rim side meets the finger first and
        # pushes hardest, so the first harmonic of the force gives the direction of the high (heavy) side. The
        # finger and the pull hands both sit on the -x side; the angle is kept as -theta (the clay angle there is
        # pi - theta), and the next pull (pull.sync_gap_mm) uses the same -theta, so the pi cancels. The sensor lag
        # tau is taken off
        rec = []
        w = 2 * np.pi * self.cfg["wheel"]["rpm"] / 60.0
        lag = self.cfg["sensor"]["tau"]

        def meas(ctx):
            f = press(ctx, "R", -Z)
            rec.append((-(ctx.theta - w * lag), f))
            return f

        i_rim = self.rim_i

        def estimate(ctx):
            a = np.array(rec)
            on = a[a[:, 1] > 0.0] if len(a) else a
            if len(on) < 20:
                return
            phi, f = on[:, 0], on[:, 1]
            z1 = np.sum(f * np.exp(1j * phi))
            self.heavy = (float(np.angle(z1)), float(np.abs(z1) / max(np.sum(f), 1e-9)))
            ctx.events.append((round(ctx.t, 3), f"rim{i_rim} heavy side {np.degrees(self.heavy[0]):.0f} deg"
                                                 f" (force harmonic {self.heavy[1]:.2f})"))

        ad = Admit("rz", meas, c["force"], c["gain"], c["vmax"], sign=-1.0,
                   lo=lambda ctx: lim["lo"], t_max=c["t_press"], name=f"rim{self.rim_i}")
        return segs[:k] + [Call(set_lo), Call(lambda ctx: rec.clear()), ad, Call(estimate)] + segs[k + 2:]
