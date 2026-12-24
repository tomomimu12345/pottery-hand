"""Segments that move the kinematic tools. A segment is started once and stepped every substep until it is done.

The context `ctx` holds the time, the latest particle positions (updated once per frame), the latest measurements,
the current phase's scalar controls `ctx.s`, the phase's `ctx.layout` (scalars -> tool poses) and the tool poses
`ctx.pose[actor] = (position, quaternion, joint dict)` that the episode writes into the simulation.
"""

from __future__ import annotations

import numpy as np

from ..sim.geometry import nlerp


def lerp_pose(a, b, u):
    pa, qa, ja = a
    pb, qb, jb = b
    j = None
    if ja is not None or jb is not None:
        ja, jb = ja or {}, jb or {}
        j = {k: (1 - u) * ja.get(k, 0.0) + u * jb.get(k, 0.0) for k in set(ja) | set(jb)}
    return (1 - u) * np.asarray(pa) + u * np.asarray(pb), nlerp(qa, qb, u), j


def smooth(u):
    return u * u * (3 - 2 * u)


class Segment:
    name = "segment"

    def start(self, ctx):
        pass

    def step(self, ctx) -> bool:
        return True


class Call(Segment):
    """Run fn(ctx) once (set the phase, the layout, record a mark)."""

    def __init__(self, fn):
        self.fn = fn

    def start(self, ctx):
        self.fn(ctx)


class Hold(Segment):
    def __init__(self, dur):
        self.dur = dur

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        if ctx.layout is not None:
            ctx.layout(ctx)
        return ctx.t >= self.t0 + self.dur


class Lin(Segment):
    """Move the phase scalars linearly to `target` (dict, or callable(ctx) -> dict) over `dur` seconds, or at `speed`
    (units per second, for the largest change) when dur is None."""

    def __init__(self, target, dur=None, speed=None, ease=False):
        self.target, self.dur, self.speed, self.ease = target, dur, speed, ease

    def start(self, ctx):
        tg = self.target(ctx) if callable(self.target) else self.target
        self.a = {k: ctx.s[k] for k in tg}
        self.b = dict(tg)
        self.t0 = ctx.t
        d = self.dur
        if d is None:
            d = max([abs(self.b[k] - self.a[k]) for k in tg] + [0.0]) / self.speed
        self.T = max(d, 1e-9)

    def step(self, ctx):
        u = min(1.0, (ctx.t - self.t0) / self.T)
        if self.ease:
            u = smooth(u)
        for k in self.b:
            ctx.s[k] = (1 - u) * self.a[k] + u * self.b[k]
        ctx.layout(ctx)
        return u >= 1.0


class PoseMove(Segment):
    """Move whole tool poses to `target(ctx) -> {actor: pose}` (eased), e.g. between phases."""

    def __init__(self, target, dur):
        self.target, self.dur = target, dur

    def start(self, ctx):
        cur = dict(ctx.pose)
        self.b = self.target(ctx)  # may run a layout that writes ctx.pose: restore the current poses
        ctx.pose.clear()
        ctx.pose.update(cur)
        self.a = {k: ctx.pose[k] for k in self.b}
        self.t0 = ctx.t

    def step(self, ctx):
        u = smooth(min(1.0, (ctx.t - self.t0) / self.dur))
        for k in self.b:
            ctx.pose[k] = lerp_pose(self.a[k], self.b[k], u)
        return u >= 1.0


class Rise(Segment):
    """Pull: hold the gap and raise the pinch at constant speed up to z_end, with optional slowing and gap release
    near the rim and an inward taper of the pinch line. Closed loop on the rim height measured every frame."""

    def __init__(self, z_end, speed, slow_zone=0.0, slow_speed=0.003, release_zone=0.0, open_gap=None, taper=0.0):
        self.z_end, self.v, self.slow_zone, self.v_slow = z_end, speed, slow_zone, slow_speed
        self.release_zone, self.open_gap, self.taper = release_zone, open_gap, taper

    def start(self, ctx):
        self.z0, self.gap0, self.mid0 = ctx.s["z"], ctx.s["gap"], ctx.s["mid"]
        self.t_prev = ctx.t

    def step(self, ctx):
        dt = ctx.t - self.t_prev
        self.t_prev = ctx.t
        z = ctx.s["z"]
        rim = ctx.meas["rim_z"]  # world height of the rim
        v = self.v
        if self.slow_zone > 0 and z > rim - self.slow_zone:
            v = self.v_slow
        z = min(self.z_end, z + v * dt)
        ctx.s["z"] = z
        if self.release_zone > 0 and self.open_gap is not None:
            u = np.clip((z - (rim - self.release_zone)) / self.release_zone, 0.0, 1.0)
            ctx.s["gap"] = self.gap0 + u * (self.open_gap - self.gap0)
        if self.taper:
            ctx.s["mid"] = self.mid0 - self.taper * (z - self.z0) / max(self.z_end - self.z0, 1e-6)
        ctx.layout(ctx)
        return z >= self.z_end


class ForceClose(Segment):
    """Centring by force: both palms move together (symmetric about the axis) with an admittance law on the mean
    inward force of the two hands, v = gain (F_set - F_mean), clipped; then hold for `hold` seconds."""

    def __init__(self, force, gain, vmax, r_min, hold, actors=("L", "R")):
        self.F, self.gain, self.vmax, self.r_min, self.hold = force, gain, vmax, r_min, hold
        self.actors = actors

    def start(self, ctx):
        self.t0 = ctx.t
        self.t_prev = ctx.t

    def step(self, ctx):
        dt = ctx.t - self.t_prev
        self.t_prev = ctx.t
        f = np.mean([ctx.force_in.get(a, 0.0) for a in self.actors])
        v = np.clip(self.gain * (self.F - f), -self.vmax, self.vmax)
        ctx.s["r"] = max(self.r_min, ctx.s["r"] - v * dt)
        ctx.layout(ctx)
        return ctx.t >= self.t0 + self.hold


# ---------------------------------------------------------------- force control
# A hand's measured force is the force of the clay on the hand (ideal sensor: the sum of the MPM collider impulses
# on its bodies, per frame, optionally low-passed and with noise; see episode.py). The pressing force along a unit
# direction d (the direction the hand pushes the clay) is F = -f . d.


def press(ctx, actor, d):
    f = ctx.fsens.get(actor)
    return 0.0 if f is None else float(-(np.asarray(f) @ np.asarray(d, float)))


class Admit(Segment):
    """Admittance control of one phase scalar `key` toward a force set-point:

        ds/dt = sign * gain * (F_set - F),  clipped to |ds/dt| <= vmax and lo <= s <= hi,

    where F = meas(ctx) is the measured pressing force (low-passed with time constant tau if tau > 0) and sign = -1 if decreasing s presses harder (closing a
    radius, lowering a hand). The segment ends when done(ctx, self) is true, or after t_max seconds. Every frame
    it writes ctx.ctrl (set-point, measured force, error) for the log."""

    def __init__(self, key, meas, F_set, gain, vmax, sign=-1.0, lo=-np.inf, hi=np.inf, done=None, t_max=10.0,
                 name="admit", tau=0.0):
        self.key, self.meas, self.F_set, self.gain, self.vmax = key, meas, F_set, gain, vmax
        self.tau = tau  # the law acts on the force low-passed with this time constant (e.g. one wheel turn)
        self.sign, self.lo, self.hi, self.done, self.t_max, self.name = sign, lo, hi, done, t_max, name

    def start(self, ctx):
        self.t0 = self.t_prev = ctx.t
        self.reached = False  # set-point reached once: tracking error counts from here
        self.at_bound = 0.0  # time spent at the position limit
        self.Ff = None

    def lo_(self, ctx):
        return self.lo(ctx) if callable(self.lo) else self.lo

    def hi_(self, ctx):
        return self.hi(ctx) if callable(self.hi) else self.hi

    def step(self, ctx):
        dt = ctx.t - self.t_prev
        self.t_prev = ctx.t
        Fs = self.F_set(ctx) if callable(self.F_set) else self.F_set
        F = self.meas(ctx)
        if self.tau > 0:
            self.Ff = F if self.Ff is None else self.Ff + dt / (self.tau + dt) * (F - self.Ff)
            F = self.Ff
        if F >= Fs:
            self.reached = True
        v = np.clip(self.sign * self.gain * (Fs - F), -self.vmax, self.vmax)
        lo, hi = self.lo_(ctx), self.hi_(ctx)
        s = float(np.clip(ctx.s[self.key] + v * dt, lo, hi))
        bound = (s <= lo + 1e-6 and self.sign < 0) or (s >= hi - 1e-6 and self.sign > 0)
        self.at_bound = self.at_bound + dt if bound else 0.0
        ctx.s[self.key] = s
        ctx.ctrl = {"name": self.name, "F_set": float(Fs), "F": float(F), "err": float(F - Fs),
                    "track": bool(self.reached), "bound": bool(bound)}
        ctx.layout(ctx)
        if self.done is not None and self.done(ctx, self):
            return True
        return ctx.t >= self.t0 + self.t_max


class PinchRise(Segment):
    """Wall pull under force control. The inner and outer hands close on the wall (the gap shrinks at close_speed)
    until the pinch force (mean of the two hands' radial pressing forces) reaches F_pinch; then the pair rises at
    speed v while the gap follows an admittance law on the pinch force,

        d(gap)/dt = gain * (F - F_set(z)),  clipped to -close_vmax <= d(gap)/dt <= vmax and gap_min <= gap,

    and the wall mid-line follows the difference of the two hands' forces (if pair is given: pair(ctx) returns the
    inner and the outer hand's radial pressing force; d(mid)/dt = mid_gain * (F_outer - F_inner), clipped to
    mid_vmax), so the pair centres itself on the wall when the measured wall position was off. Over the last
    release_zone below the rim the set-point falls linearly to release_frac * F_pinch, so the hands ease off at the
    rim. Ends at z_end, or if closing takes longer than t_close."""

    def __init__(self, meas, F_pinch, v, z_end, gain, vmax, close_speed, gap_min, gap_max, release_zone=0.0,
                 release_frac=0.2, taper=0.0, t_close=4.0, name="pull", pair=None, mid_gain=0.0, mid_vmax=0.004,
                 close_vmax=None, gap_mode=False, touch_n=0.3, force_max=15.0, lost_s=1.0, back_off=0.004, release_open=0.0,
                 slow_zone=0.0, slow_rise=0.003, sync=None, sync_vmax=0.02):
        self.meas, self.F, self.v, self.z_end = meas, F_pinch, v, z_end
        # sync(ctx): extra gap [m] synchronised with the wheel angle (heavy side wider); the gap then moves at up to
        # sync_vmax to follow it
        self.sync, self.sync_vmax = sync, sync_vmax
        # gap_mode: the gap is commanded. It closes by position to gap_min and stays there while rising; the
        # sensors only (1) start the rise once both hands touch the wall (each reads > touch_n), (2) open the gap when
        # the pinch force exceeds force_max, and (3) end the pull, opening the gap by back_off, when both hands lose
        # contact for lost_s below the release zone (the wall tore or left the hands)
        self.gap_mode, self.touch_n, self.force_max = gap_mode, touch_n, force_max
        self.lost_s, self.back_off = lost_s, back_off
        # near the rim (gap_mode): over release_zone below the rim the gap opens linearly by release_open, and within
        # slow_zone below the rim the pair rises at slow_rise (potters ease off and slow down at the rim)
        self.release_open, self.slow_zone, self.slow_rise = release_open, slow_zone, slow_rise
        self.gain, self.vmax, self.close_speed = gain, vmax, close_speed
        self.gap_min, self.gap_max = gap_min, gap_max
        self.release_zone, self.release_frac, self.taper = release_zone, release_frac, taper
        self.t_close, self.name = t_close, name
        self.pair, self.mid_gain, self.mid_vmax = pair, mid_gain, mid_vmax
        self.close_vmax = vmax if close_vmax is None else close_vmax

    def start(self, ctx):
        self.t0 = self.t_prev = ctx.t
        self.rising = False
        self.z0, self.mid0 = ctx.s["z"], ctx.s["mid"]
        self.dmid = 0.0  # mid-line shift from the force difference
        self.t_lost = None
        self.event = None

    def F_set(self, ctx, z):
        if self.release_zone <= 0:
            return self.F
        rim = ctx.meas["rim_z"]
        u = np.clip((z - (rim - self.release_zone)) / self.release_zone, 0.0, 1.0)
        return self.F * (1.0 - u * (1.0 - self.release_frac))

    def step(self, ctx):
        dt = ctx.t - self.t_prev
        self.t_prev = ctx.t
        F = self.meas(ctx)
        if self.pair is not None and self.mid_gain > 0:
            Fi, Fo = self.pair(ctx)
            self.dmid += float(np.clip(self.mid_gain * (Fo - Fi), -self.mid_vmax, self.mid_vmax)) * dt
            ctx.s["mid"] = self.mid0 + self.dmid
        z = ctx.s["z"]
        if self.gap_mode:
            return self._step_gap(ctx, dt, F, z)
        if not self.rising:
            Fs = self.F
            ctx.s["gap"] = max(self.gap_min, ctx.s["gap"] - self.close_speed * dt)
            if F >= self.F or ctx.s["gap"] <= self.gap_min + 1e-6 or ctx.t > self.t0 + self.t_close:
                self.rising = True
                self.t_rise = ctx.t
                # the gap may open again up to where contact was made (no jump down to gap_max)
                self.gap_hi = max(self.gap_max, ctx.s["gap"])
                ctx.mark(f"{self.name}_closed")
        else:
            z = min(self.z_end, z + self.v * dt)
            ctx.s["z"] = z
            Fs = self.F_set(ctx, z)
            # the gap opens fast when the force is too high, and closes at most at close_vmax when it is too low
            # (closing fast where the wall thins near the rim squeezed the top off in the fast test)
            dg = np.clip(self.gain * (F - Fs), -self.close_vmax, self.vmax)
            ctx.s["gap"] = float(np.clip(ctx.s["gap"] + dg * dt, self.gap_min, self.gap_hi))
            if self.taper:
                ctx.s["mid"] = self.mid0 + self.dmid - self.taper * (z - self.z0) / max(self.z_end - self.z0, 1e-6)
        ctx.ctrl = {"name": self.name, "F_set": float(Fs), "F": float(F), "err": float(F - Fs),
                    "track": bool(self.rising), "bound": bool(ctx.s["gap"] <= self.gap_min + 1e-6)}
        ctx.layout(ctx)
        return self.rising and z >= self.z_end

    def _step_gap(self, ctx, dt, F, z):
        Fi, Fo = self.pair(ctx) if self.pair is not None else (F, F)
        touch = Fi > self.touch_n and Fo > self.touch_n
        if self.event is not None:  # backing off after a lost contact
            ctx.s["gap"] = ctx.s["gap"] + self.vmax * dt
            done = ctx.s["gap"] >= self.gap_back
        elif not self.rising:
            ctx.s["gap"] = max(self.gap_min, ctx.s["gap"] - self.close_speed * dt)
            if (ctx.s["gap"] <= self.gap_min + 1e-6 and touch) or ctx.t > self.t0 + self.t_close:
                self.rising = True
                self.t_rise = ctx.t
                ctx.mark(f"{self.name}_closed")
            done = False
        else:
            rim = ctx.meas["rim_z"]
            slow = self.slow_zone > 0 and z > rim - self.slow_zone
            z = min(self.z_end, z + (self.slow_rise if slow else self.v) * dt)
            ctx.s["z"] = z
            g_cmd = self.gap_min
            if self.release_zone > 0 and self.release_open > 0:
                g_cmd += self.release_open * float(np.clip((z - (rim - self.release_zone)) / self.release_zone, 0, 1))
            up, down = self.vmax, self.close_vmax
            if self.sync is not None:
                g_cmd += self.sync(ctx)
                up = down = max(self.sync_vmax, self.vmax)
            if F > self.force_max:  # force limit: open
                ctx.s["gap"] += self.vmax * dt
            elif ctx.s["gap"] < g_cmd:
                ctx.s["gap"] = min(g_cmd, ctx.s["gap"] + up * dt)
            else:
                ctx.s["gap"] = max(g_cmd, ctx.s["gap"] - down * dt)
            below = z < ctx.meas["rim_z"] - max(self.release_zone, 0.010)
            if not (Fi > self.touch_n or Fo > self.touch_n) and below and ctx.t > self.t_rise + 1.0:
                self.t_lost = ctx.t if self.t_lost is None else self.t_lost
                if ctx.t - self.t_lost >= self.lost_s:
                    self.event = "lost"
                    self.gap_back = ctx.s["gap"] + self.back_off
                    ctx.mark(f"{self.name}_lost")
            else:
                self.t_lost = None
            done = z >= self.z_end
        ctx.ctrl = {"name": self.name, "F_set": float(self.force_max), "F": float(F), "err": float(F - self.force_max),
                    "track": bool(self.rising), "bound": bool(ctx.s["gap"] <= self.gap_min + 1e-6),
                    "touch": bool(touch), "event": self.event}
        ctx.layout(ctx)
        return done
