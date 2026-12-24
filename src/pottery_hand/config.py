"""Episode parameters: defaults, YAML/JSON loading and deep merging.

All lengths are metres, forces newtons, times seconds, unless a key ends in _mm.
A parameter file may name a base file with `base: other.yaml`; its values are merged on top of that base.
"""

from __future__ import annotations

import copy
import json
import os

import yaml

DEFAULTS = {
    "name": "episode",
    "seed": 0,
    "clay": {
        # start: "lump" (solid cylinder, off-centre) or "opened" (centred, already opened; the v2 wall-pull start)
        "start": "lump",
        # a low, wide lump (same 0.44 kg as 38 x 50 mm): centring squeezes it up to about 43 x 48 mm, a disc lower than
        # its diameter as potters open it. From 38 x 50 mm centring made a 36 x 57 mm column, and a palm pressing
        # from above only dented its middle or spread its top into a cap (the unpublished development log)
        "radius": 0.046, "height": 0.034, "offset": 0.005,
        "opened": {"r_out": 0.040, "r_in": 0.025, "height": 0.060, "floor": 0.010},
        "spacing": 0.00125, "voxel": 0.0025,
        # Yield: 27 kPa uniaxial (Andrade et al. 2010, Table 4, clay A2). Newton's yield_stress caps the deviatoric
        # stress (sqrt(J2)), so a uniaxial yield of 27 kPa is yield_stress 27/sqrt(3) = 15.6 kPa. The earlier 25 kPa
        # acted as about 42 kPa uniaxial (an unpublished clay compression check). E 0.3 MPa, the low end of the reported
        # 0.3 to 3 MPa, gives the paper's gradual knee (about 7.5 % strain; 1 MPa knees at 2.8 %). The tensile limit
        # caps the mean stress; it was set equal to yield_stress for stability (not measured) and keeps that ratio.
        "young": 0.3e6, "poisson": 0.4, "yield_stress": 15.6e3, "tensile": 15.6e3, "density": 1950.0,
        "viscosity": 0.0,
        "wheel_adhesion": 2.0e5,
    },
    # wheel head radius 115 mm (a tabletop wheel or a bat): with a level palm on the lump the Shadow Hand's forearm
    # passes over the wheel only beyond r = 122 mm, so on a 150 mm head the palm had to tilt and stopped 13 mm above
    # the wheel, leaving the base of the lump off centre (the unpublished development log, 12-16)
    "wheel": {"rpm": 90.0, "radius": 0.115, "top": 0.05, "ramp": 0.3},
    "solver": {"substeps": 12, "fps": 60, "iterations": 50, "tolerance": 1.0e-5, "force_every": 3,
               "graph": True,  # CUDA graph capture of the solver step (2x faster, same results)
               "cell_capacity": 6.0},  # persistent sparse grid: capacity = this x the cells of the start shape
    # tools: "hands" (two Shadow Hands) or "capsules" (the v2 kinematic capsule tools, used for the rim study)
    "tools": "hands",
    "mu": 0.05,  # wet hands
    "sequence": ["centre", "seal", "cone", "open", "pull", "rim", "pull", "rim", "pull", "rim", "finish"],
    # finishing tools after the last rim press (phases.py finish): a needle trims the rim at the lowest rim sector
    # minus rim_below, a rib removes the skirt outside the foot below base_h; each takes revs wheel turns. The BO
    # configs leave "finish" out of the sequence, and the pot is judged before it (metrics.judge)
    "finish": {"rim_trim": True, "base_trim": True, "revs": 1.5, "rim_below": 0.002, "base_h": 0.008,
               "base_margin": 0.001},
    # control: "force" (phases.py: hand poses that keep the hands apart, force set-points) or "position"
    # (phases_position.py: the earlier scripted paths, used by the rim study and the first BO)
    "control": "force",
    # force sensing for the controllers. tactile: one taxel per finger link (knuckle, proximal, middle and distal of
    # the four fingers, middle and distal of the thumb). The pads pinch from inside; the outside fist pinches with its
    # knuckle links, so those carry taxels too. Contacts on the palm and the thumb base are not seen. Each taxel has Gaussian noise
    # of noise_frac * full_scale per axis and a first-order lag tau [s]. ideal (sensor: ideal): the sum of the collider
    # impulses on the whole hand, without noise or lag. The noise and lag are assumptions (README, "Force sensing")
    # tactile_wrist (default): the palm phases (centring, coning) read a wrist force/torque sensor instead, the
    # contact force on the whole hand with noise 2 % of an assumed 100 N full scale and the same lag
    "sensor": {"mode": "tactile_wrist", "noise_frac": 0.02, "full_scale": 10.0, "tau": 0.025,
               "wrist_full_scale": 100.0, "wrist_phases": ["centre", "cone"]},
    # pose design (phases.py). Centring: the side palms' fingers point centre_pitch [rad] down and the wrists deviate
    # by centre_wrj2 [rad]; the palm is nearly level and reaches the wheel, the forearms pass outside its edge. The coning
    # hand's fingers point along cone_fd. The outer fist's metacarpals point along knuckle_fd (30 deg in from the
    # wheel tangent) with the palm facing knuckle_n (vertical palm, fist on its side). The pull approach moves the
    # hands one after the other in pull_order.
    "hands": {"centre_pitch": 0.02, "centre_wrj2": 0.17, "centre_tilt": 0.0, "cone_fd": [0.0, -1.0, 0.0],
              "knuckle_fd": [0.5, -0.8660254, 0.0], "knuckle_n": [-0.8660254, -0.5, 0.0],
              "pull_order": [["R"], ["L"]]},
    "centre": {
        "mode": "position",  # position control only: "position" (closing to r_target) or "force" (ForceClose)
        "r_target": 0.036,  # position control: palm contact radius at full closing
        "close_speed": 0.002,  # position control: m/s per side
        # force control: admittance on the mean pressing force of the two palms (common mode), symmetric
        "force": 35.0,  # N per hand, mean over one turn
        "gain": 0.0004,  # m/s per N
        "vmax": 0.004,  # m/s
        # the law acts on the mean force low-passed over this many wheel turns: the hands are stiff against the
        # once-per-turn bulge of the off-centre lump and regulate the average squeeze (with tau = 0 they give way
        # to the bulge and the lump stays off centre)
        "tau_turns": 1.0,
        "r_min": 0.026,  # palm contact radius limit (the forearms touch below about 24 mm)
        "com_tol": 0.001,  # done when the centre of mass of the clay above com_z_min stays this close to the
        "com_z_min": 0.010,  # axis for one turn
        # stop rule: "ecc" (the off-centre part of the surface that turns with the clay under runout_tol, over one
        # turn; phases.ecc_stable), "runout" (surface runout 10 to 40 mm high under runout_tol for one turn; the oval
        # the flat palms press keeps it above 1 mm in contact) or "com" (above; ended with the lump 2.6 mm out of round)
        "stop": "ecc", "runout_tol": 0.001,
        "t_min": 2.0, "t_max": 20.0,
        "hold": 2.0, "release_speed": 0.002, "release": 0.003,
        "z_palm": 0.025,  # height of the palm contact (ball of the thumb) above the wheel
        "z_bottom": 0.002,  # lowest hand point at least this high above the wheel
    },
    # sealing the foot after centring: the right fingertip z_tip above the wheel starts standoff outside the foot
    # and moves inward with `force` until into_body inside the body radius (6 to 15 mm high)
    "seal": {"z_tip": 0.0008, "standoff": 0.004, "into_body": 0.001, "force": 6.0, "gain": 0.001, "vmax": 0.003,
             "hold": 1.0, "t_max": 10.0},
    # coning up and down before centring (phases.Planner.knead, sequence entry "knead"): the palms squeeze the lump
    # to r_up and hold hold_turns, then the top palm presses it down to height; `cycles` times
    "knead": {"cycles": 2, "r_up": 0.034, "hold_turns": 1.0, "height": 0.040,
              "force": 80.0, "t_max": 15.0,
              # a 30 mm column 77 mm tall leaned over once the palms let go (medium_knead2, 12-19); the squeeze
              # also stalls above r_up when the palm force reaches centre.force, so it ends after t_up seconds
              "t_up": 8.0},  # pressing a 30 mm column down needs about yield x top area
    # nudge (sequence entry "nudge", tested and not used): wheel stopped, the palm on the heavy side pushed in by depth at speed
    "nudge": {"dz": 0.0, "depth": 0.004, "speed": 0.002, "hold": 0.5, "oracle": False},
    "cone": {"height": 0.050, "speed": 0.004, "hold": 0.8, "brace": True,
             "force": 15.0, "gain": 0.0003, "vmax": 0.004, "t_max": 6.0, "l_clear": 0.100,
             # side_brace: the left palm holds the outside wall (centring pose) while the right palm presses the top
             "side_brace": False, "top_x": 0.022,
             # y offsets of the top palm and the side palm in the side-braced layout: with the left hand 40 mm
             # toward -y of the right one the thumbs do not meet (hand clearance at least 15 mm over the working range)
             "top_y": -0.020, "brace_y": 0.020},
    # opening. Position control: both index fingertips at +/- d0, then apart. Force control: both index fingertips
    # press down at the axis to the floor height with `force` (mean of the two), then the hands move apart in x until
    # the mean outward force reaches the force at the floor plus widen_force
    "open": {"floor": 0.010, "d0": 0.0, "e": 0.006, "speed": 0.003, "hold": 0.3, "r_hole": 0.025, "widen_speed": 0.0015,
             "force": 20.0, "gain": 0.001, "vmax": 0.003, "t_max": 45.0,  # one fingertip alone needs about 35 s
             "widen_force": 20.0, "widen_vmax": 0.0015, "widen_t_max": 15.0,  # 8 N stalled at u 4 mm against the brace
             # the opening hands lean tilt [rad] to their own sides (right -x, left +x), their fingertips 2 e_hands
             # apart in y (3 mm between the fingertips; a steeper lean cuts the top of the wall with the finger shaft)
             "tilt": 0.25, "e_hands": 0.008,
             # plunge "both": both fingertips go down side by side; the clay between them rises as a column and
             # falls over the rim as one tongue. "right": the right fingertip goes down alone on the axis while the
             # left waits wait_h above the start height, then the left comes down beside it and both widen
             "plunge": "right", "wait_h": 0.030,
             # brace: the right fingertip plunges and widens alone toward +x while the left palm, level as in
             # centring, is held against the outside wall at +x (standoff during the plunge, then the measured
             # outer radius over brace_z less brace_squeeze). The widening runs at brace_vmax for brace_t_max
             "brace": True, "brace_z": [0.005, 0.040], "brace_standoff": 0.012, "brace_squeeze": 0.0,
             "brace_speed": 0.004, "brace_vmax": 0.0008, "brace_t_max": 25.0},
    "pull": {
        "gaps_mm": [11.0, 8.0], "rise": 0.008, "rise_top": 0.10, "close_time": 1.5, "settle": 0.3,
        "outer_lead": 0.003,  # outer contact this far below the inner one
        # outer hand: "fist" (knuckles on the wall) or "pads" (index and middle pads, leaning outer_lean along the
        # tangent and shifted outer_y; see phases.Planner.pull). The lean is negative so the fingertips trail the
        # turning clay (at the pinch, -x, the clay moves toward -y); leaning upstream (+0.8) the tips dug in
        "outer": "pads", "outer_lean": -0.8, "outer_y": 0.015,
        "slow_zone": 0.0, "slow_rise": 0.003,  # slow the rise within slow_zone below the rim
        "release_zone": 0.0,  # open the gap (position) or lower the set-point (force) over this height below the rim
        "taper": 0.0,  # inward shift of the pinch line over the whole rise (collaring)
        # force control: pinch force set-point per pull [N] (mean radial force of the two hands), gap admittance
        "force_n": [7.0, 5.0], "gain": 0.002, "gap_vmax": 0.008, "gap_close_vmax": 0.005, "close_speed": 0.004,
        "gap_min_mm": 9.0, "gap_max_mm": 20.0, "release_frac": 0.2, "t_close": 30.0,  # rise only once the pinch force or the gap floor is reached
        # the mid-line moves toward the hand that presses harder (differential mode), [m/s per N] and [m/s]. Off:
        # the outside fist always reads more than the inside pads, so the pinch walked 8 to 12 mm outward in every
        # pull, stretched the wall around and perforated it (README, "Holes in the wall")
        "mid_gain": 0.0, "mid_vmax": 0.002,
        # wheel-synchronised gap (phases.py _sync_gap): widen the gap by up to sync_gap_mm on the heavy side found by
        # the previous rim press; the gap moves at up to sync_vmax [m/s]. 0 turns it off. sync_mode "sym" instead
        # moves the gap by +-sync_frac of the gap floor (wider on the heavy side, narrower on the light side)
        "sync_gap_mm": 0.0, "sync_vmax": 0.02, "sync_mode": "widen", "sync_frac": 0.0,
        # control "gap" (default): the gap is commanded, closing by position to gap_min_mm per pull. The force
        # set-points are not used: the clay flows at its yield stress times the contact area (about 15 kPa x 300 mm2
        # = 4.5 N on the medium bench), so a set-point above that is never reached and one below it does not fix
        # the thickness. The sensors start the rise on touch (touch_n per hand), limit the pinch (force_max_n, about
        # three times the flow force) and end the pull when both hands lose contact for lost_s mid-wall, opening the
        # gap by back_off. "force": the earlier admittance on force_n
        "control": "gap", "touch_n": 0.3, "force_max_n": 15.0, "lost_s": 1.0, "back_off": 0.004,
        "release_open": 0.0,  # gap mode: the gap opens by this much over release_zone below the rim
    },
    # rim: position control presses `press` below the rim; force control presses with `force` for t_press, at
    # most max_press below the rim
    "rim": {"press": 0.0015, "hold": 0.7, "mode": "top", "force": 3.0, "gain": 0.002, "vmax": 0.005,
            "max_press": 0.003, "t_press": 2.5,
            # level: instead, go down to level_below under the lowest rim sector, pressing at most level_force,
            # for level_turns wheel turns after level_descend_s of descent (phases.py rim). level: true for every rim press,
            # "last" for the last one only (earlier levelling thickens the lip and the next pull tears it)
            "level": False, "level_force": 20.0, "level_turns": 6.0, "level_descend_s": 3.0,
            "level_below": 0.0005},
    "output": {"dir": "out", "snap_every": 4, "render": True, "video_every": 1, "log_every": 30},
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(path: str | None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            user = yaml.safe_load(f) if path.endswith((".yaml", ".yml")) else json.load(f)
        user = user or {}
        base = user.pop("base", None)
        if base:
            cfg = load(os.path.join(os.path.dirname(path), base))
        cfg = deep_merge(cfg, user)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def parse_set(items: list[str]) -> dict:
    """`--set a.b=1.5 c=[1,2]` style overrides (values parsed as YAML)."""
    out: dict = {}
    for it in items:
        k, v = it.split("=", 1)
        d = out
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d.setdefault(kk, {})
        d[ks[-1]] = yaml.safe_load(v)
    return out
