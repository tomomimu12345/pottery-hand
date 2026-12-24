"""Bayesian optimisation of the wall pulls over force set-points: search space, objective, Gaussian-process
surrogate and acquisition.

The searched parameters are what a potter sets by feel during the pulls: how hard the fingers pinch the wall in
each pull (the pinch force set-point of the force controller, phases.py) and how fast the hands rise. The objective
turns the pot's shape and defects into one number in millimetres of rim height (README, "Bayesian optimisation").
The first BO (unpublished results) searched pinch gaps in mm instead; its space is kept as SPACE_GAP.
"""

from __future__ import annotations

import numpy as np

from . import metrics as M
from scipy.stats import norm, qmc

# name, unit, low, high, hand-tuned value (configs/full.yaml)
# ranges for the tactile_wrist sensor, from two full-resolution pull-1 runs from the opened lump (out/bo/box/):
# at 4 N the pinch barely thinned the wall (17 mm) and lost contact half way up, so less force does nothing; at
# 10 N the rim reached 124 mm but the wall twisted by 67 degrees (a failure), so the box runs past that to 12 N for
# the success classifier to see the failure side. Pull 2 works on a thinner wall and gets a lower box. No measured
# potter forces exist to set them (unpublished notes on clay data)
SPACE_FORCE = [  # the second BO (an earlier unpublished search): force-controlled pulls
    ("F1_n", "N", 4.0, 12.0, 7.0),  # pinch force set-point in pull 1
    ("F2_n", "N", 2.0, 10.0, 5.0),  # pinch force set-point in pull 2
    ("rise_mm_s", "mm/s", 4.0, 14.0, 8.0),  # rise speed of both pulls
]
# the third BO (results/bo_gap3/): commanded gaps (pull.control gap), three pulls. The clay flows at its yield stress
# times the contact area, so the force set-points never bind and the gap floors set the wall (README, "Force
# sensing"). Bounds from the medium pull bench (the unpublished development log, 12-17): pull 1 tore at a 5 mm floor on the 17 mm opened
# wall and barely thinned it at 12 mm; pull 2 at 6 mm and pull 3 at 4 mm gave walls of 9 and 8 mm without tearing.
# The rise speed runs from 2 mm/s (1.3 mm per turn) to the earlier 8 mm/s
SPACE = [
    ("gap1_mm", "mm", 6.0, 12.0, 9.0),  # gap floor in pull 1
    ("gap2_mm", "mm", 4.0, 9.0, 6.0),  # gap floor in pull 2
    ("gap3_mm", "mm", 2.5, 7.0, 4.0),  # gap floor in pull 3
    ("rise_mm_s", "mm/s", 2.0, 8.0, 4.0),  # rise speed of all three pulls
]
SPACE_GAP = [  # the first BO (unpublished results): position-controlled pulls
    ("gap1_mm", "mm", 8.0, 14.0, 11.0), ("gap2_mm", "mm", 5.0, 11.0, 8.0), ("rise_mm_s", "mm/s", 4.0, 14.0, 8.0),
    ("release_mm", "mm", 0.0, 20.0, 10.0)]
NAMES = [s[0] for s in SPACE]
LO = np.array([s[2] for s in SPACE])
HI = np.array([s[3] for s in SPACE])
BASE = np.array([s[4] for s in SPACE])

# objective: J = rim - K * sum(defect / tolerance), in mm of rim height. A failed run is listed with J_FAIL, but
# the GP is fitted on the successful runs only (fit_gp), so J_FAIL does not enter the search
K_MM = 10.0
# wall_mean: distance of the mean wall thickness from 6 mm, the middle of the 5 to 7 mm of real thrown walls
# (unpublished development notes). Added on 2026-12-15 from evaluation e004 on; earlier rows were rescored (README)
WALL_TARGET_MM = 6.0
TOL = {"wall_std_mm": 2.0, "flare_abs_mm": 5.0, "twist_max_deg": 45.0, "outer_sheet": 0.05, "clay_lost": 0.01,
       "wall_mean": 2.0, "rim_sd": 3.0}
# rim_sd: the standard deviation of the rendered rim height over 72 sectors (metrics.rim_profile), before the
# finishing tools. Added 2026-12-16 with the perforation failure; the position-controlled full episode has 1.5 mm
J_FAIL = 30.0


def to_unit(x):
    return (np.asarray(x, float) - LO) / (HI - LO)


def from_unit(u):
    return LO + np.asarray(u, float) * (HI - LO)


def overrides(x):
    """Command-line overrides for scripts/run/run_episode.py (--set ...)."""
    g1, g2, g3, rise = x
    return [f"pull.gap_min_mm=[{g1:.3f},{g2:.3f},{g3:.3f}]", f"pull.rise={rise * 1e-3:.6f}"]


def sobol(n, seed=0):
    return qmc.Sobol(len(SPACE), scramble=True, seed=seed).random(n)


def evaluate(summary, skip=()):
    """metrics.json summary -> (objective, failure class or "", flat metrics). A hard failure gets J_FAIL.
    Everything is measured before the finishing tools (pre_finish): the needle and rib cuts remove particles and are
    not done by the hands, so they must not change a score or a failure. Failure classes in `skip` are reported in
    the metrics (off_centre, com_pre_mm) but do not fail the run: the BO starts from a lump already 2.5 mm off
    centre, which no pull setting can change."""
    h, f = summary["headline"], dict(summary["failures"])
    fin = summary["stages"].get("final", {})
    pre = summary["stages"].get("pre_finish", {})
    if pre.get("com_off_mm") is not None:
        f["off_centre"] = bool(pre["com_off_mm"] > M.OFF_CENTRE_MM)
    th = fin.get("thick", {}) or {}
    forces = summary.get("forces", {})

    def fmean(ph, a):
        v = (forces.get(ph) or {}).get(a)
        return None if v is None else v["mean"]

    m = {"rim_mm": h["rim_mm"], "wall_mean_mm": h["wall_mean_mm"], "wall_std_mm": h["wall_std_mm"],
         "wall_min_mm": th.get("min"), "flare_mm": h["flare_mm"], "twist_max_deg": h["twist_max_deg"],
         "outer_sheet": h["outer_sheet"], "skirt": h["skirt"], "clay_lost": h["clay_lost"],
         "runout_mm": h["runout_mm"], "perf_gap_deg": h.get("perf_gap_deg"), "floor_max_mm": summary.get("floor_max_mm"),
         "com_final_mm": fin.get("com_off_mm"), "com_pre_mm": pre.get("com_off_mm"), "off_centre": bool(f["off_centre"]), "rim_final_mm": fin.get("rim_mm"), "rim_sd_mm": h.get("rim_sd_mm"),
         "rim_p2p_mm": h.get("rim_p2p_mm"), "top_gap_deg": h.get("top_gap_deg"),
         "F_pull1_L": fmean("pull1", "L"), "F_pull1_R": fmean("pull1", "R"),
         "F_pull2_L": fmean("pull2", "L"), "F_pull2_R": fmean("pull2", "R")}
    fc = summary.get("force_control", {})
    for n in ("pull1", "pull2"):
        e = fc.get(n) or {}
        m[f"Ftrack_{n}"], m[f"err_rms_{n}"] = e.get("F_mean"), e.get("err_rms")
    cl = summary.get("clearance_mm") or {}
    m["d_hands_min_mm"] = min((v["hands"] for v in cl.values()), default=None)
    m["d_wheel_min_mm"] = min((v["wheel"] for v in cl.values()), default=None)
    fail = ""
    if f.get("hands_overlap"):
        fail = "hands_overlap"
    elif f.get("hand_wheel"):
        fail = "hand_wheel"
    elif f.get("lifted"):  # the pinch carried the pot up off the wheel
        fail = "lifted"
    elif summary.get("failed_run"):
        fail = "nan" if "NaN" in summary["failed_run"] else "off_wheel"
    elif f["torn_or_lost"]:
        fail = "torn"
    elif f["collapsed"]:
        fail = "collapsed"
    elif f["twisted"]:
        fail = "twisted"
    elif f["off_centre"] and "off_centre" not in skip:
        fail = "off_centre"
    elif f.get("perforated"):  # checked last, so the earlier failure classes keep their names
        fail = "perforated"
    elif any(m[k] is None for k in ("rim_mm", "wall_std_mm", "flare_mm", "twist_max_deg")):
        fail = "no_wall"
    if fail:
        return J_FAIL, fail, m
    d = {"wall_std_mm": m["wall_std_mm"], "flare_abs_mm": abs(m["flare_mm"]), "twist_max_deg": m["twist_max_deg"],
         "outer_sheet": m["outer_sheet"], "clay_lost": m["clay_lost"],
         "wall_mean": abs(m["wall_mean_mm"] - WALL_TARGET_MM), "rim_sd": m["rim_sd_mm"] or 0.0}
    pen = {k: K_MM * d[k] / TOL[k] for k in TOL}
    m.update({f"pen_{k}": v for k, v in pen.items()})
    # the rim is scored before the finishing tools: the needle cut would level the rim the hands left uneven
    # (12-19). The BO runs did run the finish; their table was rescored with this code (rescore_bo.py)
    return float(m["rim_mm"] - sum(pen.values())), "", m


# ---------------------------------------------------------------- surrogate
def fit_gp(U, y, seed=0, ok=None):
    """GP of the objective. With ok given, only the successful runs are fitted; the failures enter through the
    success classifier. (Fitting failures at J_FAIL ranks them against the successes, which breaks whenever the
    penalties move the successes below J_FAIL, as the wall-thickness term did.)"""
    if ok is not None and ok.sum() >= 2:
        U, y = U[ok], y[ok]
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    k = (ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.full(U.shape[1], 0.3), length_scale_bounds=(0.05, 5.0), nu=2.5)
         + WhiteKernel(1e-2, (1e-6, 1.0)))
    gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=8, random_state=seed)
    gp.fit(U, y)
    return gp


def fit_gpc(U, ok, seed=0):
    """GP classifier of success; None while all evaluations share one class."""
    if ok.all() or (~ok).all():
        return None
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern

    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.full(U.shape[1], 0.3), length_scale_bounds=(0.05, 5.0), nu=2.5)
    return GaussianProcessClassifier(k, n_restarts_optimizer=4, random_state=seed).fit(U, ok.astype(int))


def p_success(gpc, U):
    return np.ones(len(U)) if gpc is None else gpc.predict_proba(U)[:, 1]


def expected_improvement(gp, U, best, xi=0.01):
    mu, sd = gp.predict(U, return_std=True)
    sd = np.maximum(sd, 1e-9)
    s = gp._y_train_std if np.ndim(gp._y_train_std) == 0 else float(np.ravel(gp._y_train_std)[0])
    imp = mu - best - xi * s
    z = imp / sd
    return imp * norm.cdf(z) + sd * norm.pdf(z), mu, sd


def propose(U, y, ok, seed=0, n_cand=8192):
    """Next point in [0,1]^d: maximise EI(x) * P(success | x) over Sobol candidates and perturbations of the best
    points (constrained EI, Gardner et al. 2014)."""
    gp = fit_gp(U, y, seed, ok)
    gpc = fit_gpc(U, ok, seed)
    rng = np.random.default_rng(seed)
    best = y[ok].max() if ok.any() else y.max()
    cand = [qmc.Sobol(U.shape[1], scramble=True, seed=seed + 1000).random(n_cand)]
    for i in np.argsort(-np.where(ok, y, -np.inf))[:3]:
        cand.append(np.clip(U[i] + rng.normal(0, 0.05, (1024, U.shape[1])), 0, 1))
    C = np.vstack(cand)
    ei, mu, sd = expected_improvement(gp, C, best)
    ps = p_success(gpc, C)
    a = ei * ps
    j = int(np.argmax(a))
    return C[j], {"ei": float(ei[j]), "p_success": float(ps[j]), "pred_mean": float(mu[j]), "pred_sd": float(sd[j]),
                  "kernel": str(gp.kernel_)}


def choose(U, y, ok, p_min=0.9, seed=0, n_cand=16384, tie=0.0):
    """The setting to use, chosen with a margin instead of the best evaluation: the largest GP mean minus one
    standard deviation among points whose GP probability of success is at least p_min (the largest probability of
    success if no point reaches p_min). Candidates are Sobol points and the evaluated points.

    With tie > 0, lower confidence bounds within tie of the best count as equal (tie = the run-to-run spread of J,
    7 in the gap BO); among those the point with the highest probability of success is chosen, and among equal
    probabilities the one farthest from the nearest failed evaluation."""
    gp = fit_gp(U, y, seed, ok)
    gpc = fit_gpc(U, ok, seed)
    C = np.vstack([qmc.Sobol(U.shape[1], scramble=True, seed=seed + 2000).random(n_cand), U])
    mu, sd = gp.predict(C, return_std=True)
    ps = p_success(gpc, C)
    lcb = mu - sd
    sel = ps >= p_min
    j = int(np.argmax(np.where(sel, lcb, -np.inf))) if sel.any() else int(np.argmax(ps))
    if tie > 0 and sel.any():
        near = sel & (lcb >= lcb[j] - tie)
        F = U[~ok]
        dist = np.min(np.linalg.norm(C[:, None, :] - F[None], axis=2), axis=1) if len(F) else np.zeros(len(C))
        key = np.where(near, np.round(ps, 2) * 1e3 + dist, -np.inf)  # probability first, then distance
        j = int(np.argmax(key))
    F = U[~ok]
    d_fail = float(np.min(np.linalg.norm(F - C[j], axis=1))) if len(F) else None
    return C[j], {"pred_mean": float(mu[j]), "pred_sd": float(sd[j]), "lcb": float(lcb[j]), "p_success": float(ps[j]),
                  "p_min": p_min, "met": bool(sel.any()), "tie": tie, "d_fail_unit": d_fail}
