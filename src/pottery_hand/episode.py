"""Run one throwing episode: build the scene, step the solver, drive the tools, log forces and shapes, save metrics
and particle snapshots."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation

from .evaluation import metrics as M
from .sim.scene import Scene
from .sim.separation import Separation


class Ctx:
    def __init__(self, scene, cfg):
        self.scene, self.cfg = scene, cfg
        self.top = scene.top
        self.t = 0.0
        self.theta = 0.0
        self.wheel_target = 1.0  # wheel speed as a fraction of rpm, set by a phase (the potter's pedal)
        self.wheel_scale = 1.0  # the speed the wheel actually has, following wheel_target within wheel.pedal_s
        self.q = scene.q0.copy()
        self.qa = self.q
        self.s = {}
        self.layout = None
        self.pose = {}
        self.meas = {"rim_z": self.top + M.rim_height(self.q, self.top)}
        self.phase = "start"
        self.marks = {}
        self.mark_t = {}
        self.force = {}  # actor -> mean force vector on the tool over the last frame [N]
        self.force_in = {}  # actor -> inward (toward the axis) horizontal force on the clay [N], centring
        self.fsens = {}  # actor -> force sensor reading (force of the clay on the hand, filtered) [N]
        self.ctrl = None  # force controller state of the current frame (set-point, measurement, error)
        self.twist = None
        self.twists = {}
        self.events = []
        # finishing tools (phases.py): cut(ctx, q) returns a mask of particles to remove this frame, or None
        self.cut = None
        self.removed = 0

    def set_phase(self, name):
        self.phase = name
        self.events.append((round(self.t, 3), name))

    def mark(self, name):
        self.marks[name] = self.q.copy()
        self.mark_t[name] = self.t

    def start_twist(self):
        self.twist = M.Twist(self.q, self.top, self.theta, floor=self.cfg["open"]["floor"])

    def end_twist(self, name):
        if self.twist is not None:
            self.twists[name] = self.twist(self.q, self.top, self.theta)


def model_cpu(cfg):
    """The bodies and shapes of the scene (no clay) on the CPU, for the clearance check."""
    import newton

    from .sim.scene import add_bodies

    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    add_bodies(b, cfg)
    return b.finalize(device="cpu")


def run(cfg: dict, out_dir: str, log=print):
    os.makedirs(out_dir, exist_ok=True)
    t_build = time.perf_counter()
    sc = Scene(cfg)
    ctx = Ctx(sc, cfg)
    if cfg.get("control", "force") == "force":
        from .control.phases import Planner
    else:
        from .control.phases_position import Planner
    planner = Planner(sc, cfg)
    sep = Separation(model_cpu(cfg), {k: a.hand for k, a in sc.actors.items()}, sc.wheel_shape) \
        if cfg["tools"] == "hands" else None
    sens = sensor_config(cfg.get("sensor", {}))
    rng = np.random.default_rng(cfg["seed"] + 1)
    ctx.pose = planner.initial_poses()
    segs = planner.build()
    log(f"particles {sc.n}, spacing {cfg['clay']['spacing'] * 1e3:.2f} mm, voxel {cfg['clay']['voxel'] * 1e3:.2f} mm, "
        f"dt {sc.dt:.5f} s, tools {cfg['tools']}, build {time.perf_counter() - t_build:.1f} s")

    model, state, solver = sc.model, sc.state, sc.solver
    top, dt = sc.top, sc.dt
    sub = cfg["solver"]["substeps"]
    fe = cfg["solver"]["force_every"]
    names = sc.actor_names
    groups = sc.group_bodies
    group_names = list(groups)
    body_group = np.full(model.body_count + 1, -1, int)
    for gi, g in enumerate(group_names):
        body_group[groups[g]] = gi
    # tactile taxels: one per phalanx link listed in sensor.links, per hand. A taxel reports the whole contact force
    # on its link; contacts on the other links (palm, little-finger metacarpal, thumb base) are not seen
    taxel_names, taxel_body = [], []
    if cfg["tools"] == "hands":
        for nm in ("L", "R"):
            h = sc.actors[nm].hand
            for l in sens["links"]:
                if l in h.labels:
                    taxel_names.append(f"{nm}_{l}")
                    taxel_body.append(h.body(l))
    taxel_body = np.array(taxel_body, int)
    taxel_actor = [t.split("_")[0] for t in taxel_names]
    taxel_group = [t[:2] + t[2:4] for t in taxel_names]  # "R_ffdistal" -> "R_ff"
    ctx.taxel = {}
    prev_world = {}
    seg_i = -1
    seg = None

    def next_seg():
        nonlocal seg_i, seg
        while True:
            seg_i += 1
            if seg_i >= len(segs):
                seg = None
                return
            seg = segs[seg_i]
            seg.start(ctx)
            if not (seg.__class__.__name__ == "Call"):
                return

    def write_bodies():
        step = dt / cfg["wheel"].get("pedal_s", 0.5)
        ctx.wheel_scale += float(np.clip(ctx.wheel_target - ctx.wheel_scale, -step, step))
        w = sc.omega * min(1.0, ctx.t / cfg["wheel"]["ramp"]) * ctx.wheel_scale
        bq = state.body_q.numpy()
        bqd = state.body_qd.numpy()
        th = ctx.theta
        bq[sc.wheel] = (0, 0, top - 0.01, 0, 0, np.sin(th / 2), np.cos(th / 2))
        bqd[sc.wheel] = (0, 0, 0, 0, 0, w)
        for nm in names:
            a = sc.actors[nm]
            pw = a.world(ctx.pose[nm])
            cw = a.com_world(pw)
            if nm in prev_world:
                pq, pc = prev_world[nm]
                v = (cw - pc) / dt
                wv = (Rotation.from_quat(pw[:, 3:]) * Rotation.from_quat(pq[:, 3:]).inv()).as_rotvec() / dt
                fast = np.linalg.norm(v, axis=1).max() > 2.0
                if fast:
                    v[:] = 0.0
                    wv[:] = 0.0
            else:
                v = np.zeros((len(pw), 3))
                wv = np.zeros((len(pw), 3))
            bq[a.bodies] = pw
            bqd[a.bodies, :3] = v
            bqd[a.bodies, 3:] = wv
            prev_world[nm] = (pw, cw)
        state.body_q.assign(bq)
        state.body_qd.assign(bqd)
        ctx.theta += w * dt

    contact_nodes = np.zeros(len(names), int)

    def read_forces():
        imp, _, cid = solver.collect_collider_impulses(state)
        cid = cid.numpy()
        ok = cid >= 0
        bidx = np.full(len(cid), model.body_count, int)
        bidx[ok] = solver.collider_body_index.numpy()[cid[ok]]
        bidx[bidx < 0] = model.body_count
        impn = imp.numpy()
        act = sc.body_actor[bidx]
        fa = np.zeros((len(names), 3))
        np.add.at(fa, act[act >= 0], impn[act >= 0])
        fg = np.zeros((max(len(group_names), 1), 3))
        if group_names:
            gid = body_group[bidx]
            np.add.at(fg, gid[gid >= 0], impn[gid >= 0])
        fb = np.zeros((model.body_count + 1, 3))
        np.add.at(fb, bidx, impn)
        # grid nodes in contact with each actor: times the node spacing squared, an estimate of the contact area
        hit = (act >= 0) & (np.abs(impn).sum(axis=1) > 0)
        contact_nodes[:] = np.bincount(act[hit], minlength=len(names))[:len(names)]
        return fa / dt, fg / dt, fb[taxel_body] / dt

    graph = {"g": None, "n": 0}

    def step_solver():
        # optional CUDA graph capture of the solver step (after two uncaptured warm-up steps)
        if not cfg["solver"].get("graph", False) or graph["n"] < 2:
            solver.step(state, state, None, None, dt)
            graph["n"] += 1
            return
        if graph["g"] is None:
            with wp.ScopedCapture() as cap:
                solver.step(state, state, None, None, dt)
            graph["g"] = cap.graph
        wp.capture_launch(graph["g"])

    T_MAX = float(cfg["output"].get("t_max", 600.0))
    snap_every = cfg["output"]["snap_every"]
    snaps_q, snaps_b, snaps_t, snaps_ph = [], [], [], []
    recs = []
    wall = 0.0
    nsteps = 0
    fr = 0
    next_seg()
    t_start = time.perf_counter()
    failed = None
    while seg is not None and ctx.t < T_MAX:
        fa_sum = np.zeros((len(names), 3))
        fg_sum = np.zeros((max(len(group_names), 1), 3))
        ft_sum = np.zeros((len(taxel_body), 3))
        nf = 0
        wp.synchronize()
        t0 = time.perf_counter()
        for k in range(sub):
            if seg is not None and seg.step(ctx):
                next_seg()
            write_bodies()
            step_solver()
            ctx.t += dt
            if (k + 1) % fe == 0:
                fa, fg, ft = read_forces()
                fa_sum += fa
                fg_sum += fg
                ft_sum += ft
                nf += 1
        wp.synchronize()
        wall += time.perf_counter() - t0
        nsteps += sub
        q = state.particle_q.numpy()
        if not np.all(np.isfinite(q)):
            failed = f"NaN at t={ctx.t:.2f}"
            log(failed)
            break
        if ctx.cut is not None:
            rm = ctx.cut(ctx, q)
            if rm is not None and rm.any():
                # removed clay (trimmed ring, base skirt) is parked below the wheel, deactivated and left out of
                # the metrics and the render (metrics.PARK_Z)
                q[rm] = np.array([0.0, 0.0, top + M.PARK_Z])
                state.particle_q.assign(q)
                qd = state.particle_qd.numpy()
                qd[rm] = 0.0
                state.particle_qd.assign(qd)
                fl = model.particle_flags.numpy()
                fl[rm] &= ~int(newton.ParticleFlags.ACTIVE)
                model.particle_flags.assign(fl)
                ctx.removed += int(rm.sum())
        ctx.q = q
        ctx.qa = q[q[:, 2] > top + M.PARK_Z + 0.05]  # clay still in play (trimmed clay left out), for the planners
        fa, fg, ft = fa_sum / max(nf, 1), fg_sum / max(nf, 1), ft_sum / max(nf, 1)
        ctx.force = {nm: fa[i] for i, nm in enumerate(names)}
        dt_f = sub * dt
        a_lag = dt_f / (sens["tau"] + dt_f) if sens["tau"] > 0 else 1.0

        def measure(key, f, sigma):
            if sigma > 0:
                f = f + rng.normal(0.0, sigma, 3)
            if key in ctx.fsens:
                f = ctx.fsens[key] + a_lag * (f - ctx.fsens[key])
            ctx.fsens[key] = np.asarray(f, float)

        if sens["mode"] in ("tactile", "tactile_wrist") and len(taxel_body):
            # each taxel has its own noise and lag; a hand or finger reads the sum of its taxels
            for i, t in enumerate(taxel_names):
                measure(t, ft[i], sens["noise"])
            wrist = sens["mode"] == "tactile_wrist" and ctx.phase in sens["wrist_phases"]
            for i, nm in enumerate(names):
                ctx.fsens[nm + "_tactile"] = sum((ctx.fsens[t] for t, a in zip(taxel_names, taxel_actor) if a == nm),
                                                 np.zeros(3))
                if sens["mode"] == "tactile_wrist":
                    # wrist force/torque sensor: the contact force on the whole hand (palm included), own noise and lag
                    measure(nm + "_wrist", fa[i], sens["wrist_noise"])
                ctx.fsens[nm] = ctx.fsens[nm + ("_wrist" if wrist else "_tactile")]
            for g in group_names:
                ctx.fsens[g] = sum((ctx.fsens[t] for t, gg in zip(taxel_names, taxel_group) if gg == g), np.zeros(3))
        else:
            # ideal sensor: the whole hand (and each finger group including its proximal links and the palm)
            for i, nm in enumerate(names):
                measure(nm, fa[i], sens["noise"])
            for gi, g in enumerate(group_names):
                measure(g, fg[gi], sens["noise"])
        # inward horizontal force on the clay for each hand: force on the tool points away from the axis
        for nm in names:
            p = ctx.pose[nm][0]
            rxy = np.hypot(p[0], p[1])
            ctx.force_in[nm] = float((fa[names.index(nm), :2] @ (p[:2] / max(rxy, 1e-6)))) if rxy > 1e-6 else 0.0
        rim = M.rim_height(q, top)
        ctx.meas["rim_z"] = top + rim
        ctx.meas["com_off"] = M.com_offset(q, top)
        ctx.meas["com_off_body"] = M.com_offset(q, top, cfg["centre"].get("com_z_min", 0.0))
        if ctx.phase == "centre":  # the centring stop rule reads the surface runout every frame
            ro_c, _ = M.runout(q, top, 0.010, 0.040)
            ctx.meas["runout"] = ro_c
            ctx.meas["c1"] = M.first_harmonic(q, top)
        rec = {"t": round(ctx.t, 4), "phase": ctx.phase, "rim_mm": rim * 1e3,
               "com_off_mm": ctx.meas["com_off"] * 1e3, "com_body_mm": ctx.meas["com_off_body"] * 1e3, "off_wheel": int((~M.on_wheel(q, top)).sum()),
               "s": {k: float(v) for k, v in ctx.s.items()},
               "F": {nm: [float(x) for x in fa[i]] for i, nm in enumerate(names)},
               "F_in": {nm: ctx.force_in[nm] for nm in names},
               "contact_nodes": {nm: int(contact_nodes[i]) for i, nm in enumerate(names)}}
        if ctx.ctrl is not None:
            rec["ctrl"] = ctx.ctrl
            ctx.ctrl = None
        if sep is not None:
            d = sep(state.body_q.numpy())
            rec["d_hands_mm"] = d["hands"][0] * 1e3
            rec["d_wheel_mm"] = min(d["L_wheel"][0], d["R_wheel"][0]) * 1e3
            rec["d_pair"] = [d["hands"][1], d["hands"][2]]
        if group_names:
            rec["F_group"] = {g: float(np.linalg.norm(fg[i])) for i, g in enumerate(group_names)}
        if len(taxel_body):
            # taxel map: true and measured force magnitude per pad link [N], in the order of summary.taxel_names
            rec["taxel"] = [round(float(np.linalg.norm(v)), 3) for v in ft]
            if sens["mode"] != "ideal":
                rec["taxel_meas"] = [round(float(np.linalg.norm(ctx.fsens[t])), 3) for t in taxel_names]
        if fr % 6 == 0:
            ro, rmean = M.runout(q, top, 0.010, 0.040)
            rec["runout_mm"] = None if ro is None else ro * 1e3
            rec["r_mean_mm"] = None if rmean is None else rmean * 1e3
            c1 = M.first_harmonic(q, top)
            rec["c1_mm"] = None if c1 is None else [c1.real * 1e3, c1.imag * 1e3]
            if ctx.twist is not None:
                rec["twist_deg"] = ctx.twist(q, top, ctx.theta)
            fl_ = M.floor_level(q, top)
            rec["floor_mm"] = None if fl_ is None else fl_ * 1e3
        recs.append(rec)
        if fr % cfg["output"]["log_every"] == 0:
            fs = " ".join(f"{nm}={np.linalg.norm(ctx.force[nm]):5.2f}" for nm in names if nm in ("L", "R", "inner", "outer", "rim"))
            log(f"t={ctx.t:6.2f} {ctx.phase:8s} rim={rim * 1e3:5.1f} com={rec['com_off_mm']:5.2f} "
                f"off={rec['off_wheel']} |F| {fs} s={ {k: round(v * 1e3, 1) for k, v in ctx.s.items()} } "
                f"steps/s={nsteps / wall:.1f}"
                + (f" dLR={rec['d_hands_mm']:.0f} dW={rec['d_wheel_mm']:.0f}" if "d_hands_mm" in rec else "")
                + (f" {rec['ctrl']['name']} F={rec['ctrl']['F']:.1f}/{rec['ctrl']['F_set']:.1f}" if "ctrl" in rec else "")
                + (f" runout={ctx.meas['runout'] * 1e3:.2f}" if ctx.phase == "centre" and ctx.meas.get("runout")
                   is not None else "")
                + (f" ecc={ctx.meas['ecc'] * 1e3:.2f}" if ctx.phase == "centre" and ctx.meas.get("ecc") is not None
                   else ""))
        if snap_every and fr % snap_every == 0:
            snaps_q.append(q.astype(np.float16))
            snaps_b.append(state.body_q.numpy().astype(np.float32))
            snaps_t.append(ctx.t)
            snaps_ph.append(ctx.phase)
        fr += 1
        if rec["off_wheel"] > 0.5 * sc.n or rec["com_off_mm"] > cfg["output"].get("abort_com_mm", 30.0):
            failed = f"clay off the wheel or off centre (com {rec['com_off_mm']:.0f} mm) at t={ctx.t:.2f}"
            log(failed)
            break

    q_final = ctx.q.copy()
    ctx.marks["final"] = q_final
    ctx.mark_t["final"] = ctx.t
    summary = summarize(cfg, sc, ctx, recs)
    summary.update({"taxel_names": taxel_names, "sensor": sens, "failed_run": failed, "particles": sc.n, "sim_time_s": ctx.t, "wall_clock_s": wall,
                    "wall_clock_total_s": time.perf_counter() - t_start, "steps_per_s": nsteps / max(wall, 1e-9),
                    "gpu_mem_MiB": wp.get_mempool_used_mem_high(model.device) / 2**20, "events": ctx.events})
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"config": cfg, "summary": summary}, f, indent=1)
    with open(os.path.join(out_dir, "log.json"), "w") as f:
        json.dump(recs, f)
    np.savez(os.path.join(out_dir, "marks.npz"), **{k: v.astype(np.float32) for k, v in ctx.marks.items()},
             q0=sc.q0, mark_t=json.dumps(ctx.mark_t))
    if snap_every:
        np.savez(os.path.join(out_dir, "snaps.npz"), q=np.array(snaps_q), body_q=np.array(snaps_b),
                 t=np.array(snaps_t), phase=np.array(snaps_ph), top=top, spacing=cfg["clay"]["spacing"],
                 tools=cfg["tools"])
    return summary


def sensor_config(c):
    """sensor: "ideal" | "tactile" | "tactile_wrist" | a dict with mode, noise_frac, full_scale [N], tau [s].
    Noise sigma per taxel (tactile) or per hand (ideal) is noise_frac * full_scale. tactile_wrist adds a wrist
    force/torque sensor (whole-hand contact force, sigma noise_frac * wrist_full_scale, same lag) that the
    controllers read in wrist_phases (the palm phases); the other phases read the finger taxels."""
    if isinstance(c, str):
        c = {"mode": c}
    mode = c.get("mode", "tactile_wrist")
    links = [f"{f}{s}" for f in ("ff", "mf", "rf", "lf") for s in ("knuckle", "proximal", "middle", "distal")] + \
        ["thmiddle", "thdistal"]
    if mode == "ideal":
        d = {"mode": "ideal", "noise_frac": 0.0, "full_scale": 10.0, "tau": 0.0, "links": links}
    else:
        d = {"mode": mode, "noise_frac": 0.02, "full_scale": 10.0, "tau": 0.025, "links": links,
             "wrist_full_scale": 100.0, "wrist_phases": ["centre", "cone"]}
    d.update({k: v for k, v in c.items() if k != "mode"})
    if "noise" in c:  # older configs give sigma in N
        d["noise_frac"] = c["noise"] / d["full_scale"]
    d["noise"] = d["noise_frac"] * d["full_scale"]
    d["wrist_noise"] = d["noise_frac"] * d.get("wrist_full_scale", 100.0)
    return d


def _qmul(a, b):
    from .sim.geometry import quat_mul

    return quat_mul(a, b)


def _fstats(recs, phase_prefix, key):
    v = [np.linalg.norm(r["F"][key]) for r in recs if r["phase"].startswith(phase_prefix) and key in r["F"]]
    if not v:
        return None
    return {"mean": float(np.mean(v)), "max": float(np.max(v))}


def summarize(cfg, sc, ctx, recs):
    top, sp = sc.top, cfg["clay"]["spacing"]
    floor = cfg["clay"]["opened"]["floor"] if cfg["clay"]["start"] == "opened" else cfg["open"]["floor"]
    stages = {}
    for k, q in ctx.marks.items():
        stages[k] = M.pot_metrics(q, top, sp, floor)
        stages[k]["t"] = ctx.mark_t[k]
    out = {"stages": stages, "twist_deg": ctx.twists}
    # centring: runout and COM offset of the lump before and after
    if "centre_start" in ctx.marks and "centred" in ctx.marks:
        for k in ("centre_start", "centred"):
            ro, rm = M.runout(ctx.marks[k], top, 0.010, 0.040)
            out[f"runout_{k}_mm"] = ro * 1e3
            out[f"com_off_{k}_mm"] = M.com_offset(ctx.marks[k], top) * 1e3
            out[f"com_body_{k}_mm"] = M.com_offset(ctx.marks[k], top, cfg["centre"].get("com_z_min", 0.0)) * 1e3
    if "opened" in ctx.marks:
        q = ctx.marks["opened"]
        out["opened_hole_r_mm"] = (M.inner_radius(q, top, floor + 0.004, floor + 0.020) or 0.0) * 1e3
        out["opened_floor_mm"] = M.floor_thickness(q, top) * 1e3
    # forces per phase and tool
    phases = sorted({r["phase"] for r in recs})
    out["forces"] = {ph: {nm: _fstats(recs, ph, nm) for nm in sc.actor_names} for ph in phases}
    out["force_groups_mean"] = {}
    for ph in phases:
        rr = [r for r in recs if r["phase"] == ph and "F_group" in r]
        if rr:
            out["force_groups_mean"][ph] = {g: float(np.mean([r["F_group"][g] for r in rr])) for g in rr[0]["F_group"]}
    out["failures"], out["headline"] = M.judge(stages, ctx.twists)
    # clearance between the hands and from the hands to the wheel, per phase [mm]; negative = overlap
    if recs and "d_hands_mm" in recs[0]:
        out["clearance_mm"] = {ph: {"hands": float(min(r["d_hands_mm"] for r in recs if r["phase"] == ph)),
                                    "wheel": float(min(r["d_wheel_mm"] for r in recs if r["phase"] == ph))}
                               for ph in phases}
        out["failures"]["hands_overlap"] = bool(min(r["d_hands_mm"] for r in recs) < 0.0)
        out["failures"]["hand_wheel"] = bool(min(r["d_wheel_mm"] for r in recs) < 0.0)
    # lift: the floor near the axis leaves the wheel while the pinch rises (the pot is carried up)
    fl = [r["floor_mm"] for r in recs if r.get("floor_mm") is not None and str(r["phase"]).startswith("pull")]
    out["floor_max_mm"] = float(max(fl)) if fl else None
    out["failures"]["lifted"] = bool(fl and max(fl) > M.LIFT_MM)
    out["force_control"] = control_stats(recs)
    return out


def control_stats(recs):
    """Force tracking per controller: mean set-point and force, mean and RMS error and mean |error| over the
    frames after the set-point was first reached ("track"), and the time spent at a position limit."""
    by = {}
    for r in recs:
        c = r.get("ctrl")
        if c is not None:
            by.setdefault(c["name"], []).append(c)
    out = {}
    for nm, cs in by.items():
        tr = [c for c in cs if c["track"]]
        e = np.array([c["err"] for c in tr]) if tr else np.array([np.nan])
        out[nm] = {"frames": len(cs), "frames_tracking": len(tr),
                   "F_set_mean": float(np.mean([c["F_set"] for c in cs])),
                   "F_mean": float(np.mean([c["F"] for c in tr])) if tr else None,
                   "err_mean": float(np.mean(e)) if tr else None, "err_rms": float(np.sqrt(np.mean(e**2))) if tr else None,
                   "err_abs_mean": float(np.mean(np.abs(e))) if tr else None,
                   "at_limit_s": float(sum(c["bound"] for c in cs) / 60.0)}
    return out
