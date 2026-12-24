"""Shape and failure measures computed from clay particle positions (world frame, z up, wheel axis at x = y = 0).

Heights are above the wheel head. Wall measures use the "core wall": in each 4 mm height bin, the particles within
10 mm of the bin's median radius; the wall's inner and outer surfaces are their 5th and 95th radius percentiles.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

ZB = np.arange(0.0, 0.16, 0.004)
ZC = 0.5 * (ZB[:-1] + ZB[1:])
R_MAX = 0.09  # clay farther out is not part of the pot
PARK_Z = -0.3  # removed clay is parked this far below the wheel top (episode.py) and left out of the metrics


def _rz(q, top):
    return np.hypot(q[:, 0], q[:, 1]), q[:, 2] - top


def on_wheel(q, top, wheel_r=0.15):
    r, z = _rz(q, top)
    return (z > -0.005) & (r < wheel_r)


def com_offset(q, top, z_min=None):
    """Horizontal distance of the clay's centre of mass from the axis (only clay above z_min if given)."""
    s = on_wheel(q, top)
    if z_min is not None:
        s &= q[:, 2] - top > z_min
    c = q[s].mean(0) if s.sum() > 100 else q.mean(0)
    return float(np.hypot(c[0], c[1]))


def rim_height(q, top):
    r, z = _rz(q, top)
    s = (r < R_MAX) & (z > -0.005)
    return float(np.percentile(z[s], 99.5))


def rim_height_median(q, top, nsec=36):
    """Median over 36 sectors of the 98th-percentile height (less sensitive to spikes)."""
    r, z = _rz(q, top)
    a = np.arctan2(q[:, 1], q[:, 0])
    s = (r < R_MAX) & (z > -0.005)
    k = np.floor((a + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
    tops = [np.percentile(z[s & (k == j)], 98) for j in range(nsec) if (s & (k == j)).sum() > 20]
    return float(np.median(tops))


def runout(q, top, z_lo=0.010, z_hi=0.040, nsec=36, core=False):
    """Max minus min, over 36 sectors, of the outer radius in a height band: the 98th radius percentile (lump), or
    with core=True the 95th percentile of the core wall (particles within 10 mm of the sector median; flaps are
    ignored)."""
    r, z = _rz(q, top)
    a = np.arctan2(q[:, 1], q[:, 0])
    s = (z > z_lo) & (z < z_hi) & (r < R_MAX)
    k = np.floor((a + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
    rs = np.full(nsec, np.nan)
    for j in range(nsec):
        c = s & (k == j)
        if c.sum() > 10:
            if core:
                c = c & (np.abs(r - np.median(r[c])) < 0.010)
            rs[j] = np.percentile(r[c], 95 if core else 98)
    if np.all(np.isnan(rs)):
        return None, None
    return float(np.nanmax(rs) - np.nanmin(rs)), float(np.nanmean(rs))


def first_harmonic(q, top, z_lo=0.005, z_hi=0.040, nsec=36):
    """First Fourier harmonic, over the sectors, of the outer radius (98th percentile) in a height band, as a complex
    number: the lump surface is a circle offset by this vector, plus higher harmonics (the oval two flat hands
    squeeze into is a second harmonic). None if too few sectors hold clay."""
    r, z = _rz(q, top)
    a = np.arctan2(q[:, 1], q[:, 0])
    s = (z > z_lo) & (z < z_hi) & (r < R_MAX)
    k = np.floor((a + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
    rs = np.full(nsec, np.nan)
    for j in range(nsec):
        c = s & (k == j)
        if c.sum() > 10:
            rs[j] = np.percentile(r[c], 98)
    ok = ~np.isnan(rs)
    if ok.sum() < nsec // 2:
        return None
    th = -np.pi + (np.arange(nsec) + 0.5) * 2 * np.pi / nsec
    return complex(2.0 / ok.sum() * np.sum(rs[ok] * np.exp(1j * th[ok])))


def wall_profile(q, top):
    r, z = _rz(q, top)
    inner, outer = np.full(len(ZC), np.nan), np.full(len(ZC), np.nan)
    for i, (lo, hi) in enumerate(zip(ZB[:-1], ZB[1:])):
        s = (z >= lo) & (z < hi) & (r > 0.006) & (r < R_MAX)
        if s.sum() > 40:
            m = np.median(r[s])
            c = s & (np.abs(r - m) < 0.010)
            inner[i], outer[i] = np.percentile(r[c], 5), np.percentile(r[c], 95)
    return inner, outer


def wall_mid(q, top, z_lo=0.015, z_hi=0.040):
    r, z = _rz(q, top)
    s = (z > z_lo) & (z < z_hi) & (r > 0.008) & (r < R_MAX)
    return float(np.median(r[s]))


def wall_mid_top(q, top, depth=0.006):
    r, z = _rz(q, top)
    h = rim_height(q, top)
    s = (z > h - depth) & (r > 0.008) & (r < R_MAX)
    return float(np.median(r[s]))


def inner_radius(q, top, z_lo, z_hi):
    """Hole radius: 5th radius percentile of the core wall in a height band."""
    inn, _ = wall_profile(q, top)
    sel = (ZC > z_lo) & (ZC < z_hi) & np.isfinite(inn)
    return float(np.nanmedian(inn[sel])) if sel.any() else None


def floor_thickness(q, top, r_max=0.008):
    r, z = _rz(q, top)
    s = (r < r_max) & (z > -0.003)
    return float(np.percentile(z[s], 95)) if s.sum() > 20 else 0.0


def thick_stats(q, top, floor=0.010):
    inn, out = wall_profile(q, top)
    th = (out - inn) * 1e3
    rim = rim_height(q, top)
    sel = (ZC > floor + 0.004) & (ZC < rim - 0.004) & np.isfinite(th)
    if not sel.any():
        return {"mean": None, "min": None, "max": None, "std": None, "cv": None}
    t = th[sel]
    return {"mean": float(t.mean()), "min": float(t.min()), "max": float(t.max()), "std": float(t.std()),
            "cv": float(t.std() / t.mean())}


def circ_thickness_std(q, top, z_lo=0.020, z_hi=0.050, nsec=12):
    """Std over 12 sectors of the core wall thickness in a height band [mm] (round-the-pot unevenness)."""
    r, z = _rz(q, top)
    a = np.arctan2(q[:, 1], q[:, 0])
    k = np.floor((a + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
    s = (z > z_lo) & (z < z_hi) & (r > 0.006) & (r < R_MAX)
    if s.sum() < 200:
        return None
    m = np.median(r[s])
    th = []
    for j in range(nsec):
        c = s & (k == j) & (np.abs(r - m) < 0.010)
        if c.sum() > 20:
            th.append(np.percentile(r[c], 95) - np.percentile(r[c], 5))
    return float(np.std(th) * 1e3) if len(th) > 3 else None


def skirt_fraction(q, top, floor=0.010):
    """Fraction of wall particles more than 10 mm outside their bin's median radius (peeled sheets, flaps)."""
    r, z = _rz(q, top)
    n_out = n_all = 0
    for lo, hi in zip(ZB[:-1], ZB[1:]):
        s = (z >= max(lo, floor + 0.002)) & (z < hi) & (r > 0.008) & (r < R_MAX)
        if s.sum() > 40:
            m = np.median(r[s])
            n_out += int((s & (r - m > 0.010)).sum())
            n_all += int(s.sum())
    return n_out / max(n_all, 1)


def outer_sheet_fraction(q, top, floor=0.010, margin=0.003):
    """Fraction of wall particles more than `margin` outside the core wall's outer surface (outer peel)."""
    r, z = _rz(q, top)
    _, out = wall_profile(q, top)
    idx = np.clip(np.searchsorted(ZB, z) - 1, 0, len(ZC) - 1)
    s = (z > floor + 0.002) & (r > 0.006) & (r < R_MAX) & np.isfinite(out[idx])
    return float((s & (r > out[idx] + margin)).sum() / max(s.sum(), 1))


def flare(q, top):
    """Outer radius at the rim minus the outer radius 10 to 14 mm below it [mm]; > 0 means the rim flares out."""
    _, out = wall_profile(q, top)
    rim = rim_height_median(q, top)
    a = (ZC > rim - 0.005) & (ZC < rim) & np.isfinite(out)
    b = (ZC > rim - 0.016) & (ZC < rim - 0.010) & np.isfinite(out)
    if not a.any() or not b.any():
        return None
    return float((out[a].mean() - out[b].mean()) * 1e3)


def detached_fraction(q, top, spacing):
    """Fraction of particles outside the largest connected lump (voxels of 2 x spacing), or off the wheel."""
    h = 2.0 * spacing
    lo = np.array([-0.16, -0.16, top - 0.06])
    idx = np.floor((q - lo) / h).astype(int)
    ok = np.all(idx >= 0, 1)
    shape = idx[ok].max(0) + 1
    grid = np.zeros(shape, bool)
    grid[tuple(idx[ok].T)] = True
    lab, nlab = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    if nlab == 0:
        return 1.0
    sizes = np.bincount(lab[tuple(idx[ok].T)])
    sizes[0] = 0
    main = sizes.argmax()
    in_main = np.zeros(len(q), bool)
    in_main[np.where(ok)[0]] = lab[tuple(idx[ok].T)] == main
    return float(1.0 - (in_main & on_wheel(q, top)).mean())


class Twist:
    """How far the top of the wall lags its foot (relative to the wheel) since `start`, in degrees."""

    def __init__(self, q, top, theta, floor=0.010):
        self.a0 = np.arctan2(q[:, 1], q[:, 0])
        self.theta0 = theta
        r, z = _rz(q, top)
        self.low = (z < floor + 0.008) & (r > 0.012) & (r < R_MAX)

    def __call__(self, q, top, theta):
        a = np.arctan2(q[:, 1], q[:, 0]) - self.a0 - (theta - self.theta0)
        a = (a + np.pi) % (2 * np.pi) - np.pi
        r, z = _rz(q, top)
        rim = rim_height(q, top)
        hi = (z > rim - 0.012) & (r < R_MAX)
        if self.low.sum() < 20 or hi.sum() < 20:
            return None
        return float(np.degrees(np.mean(a[self.low]) - np.mean(a[hi])))


PERF_BINS = 72  # 5 degree sectors
PERF_SIGMA = 0.0035  # smoothing of the solid fraction, the same as the surface render (render.py)
PERF_ISO = 0.4  # solid fraction of the rendered surface (render.py)
# a run of hole sectors longer than this in any band is a perforated wall. The position-controlled full episode
# (an intact cylinder in its render) has 5 degrees, the tactile_wrist full episode (lace) 185 degrees
PERF_GAP_DEG = 30.0


def perforation(q, top, spacing, floor=0.010, band=0.005, below_rim=0.010):
    """Holes in the wall. The particles are turned into a solid-fraction field (particle volume spacing^3 per cell,
    Gaussian smoothing of 3.5 mm), as the surface render does. For each 5 degree sector and 5 mm height band of the
    wall, from 10 mm above the floor to 10 mm below the median rim, the largest solid fraction across the wall is
    taken; below 0.4 the wall is too thin or too loose to form a surface there, which is a hole. Returns the largest
    run of hole sectors in any band [deg], the largest fraction of hole sectors in a band, and the per-band values."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    h = 0.5 * spacing
    lo = np.array([-R_MAX, -R_MAX, top - 0.004])
    hi = np.array([R_MAX, R_MAX, top + 0.16])
    nb = np.ceil((hi - lo) / h).astype(int)
    H, _ = np.histogramdd(q, bins=nb, range=list(zip(lo, lo + nb * h)))
    F = gaussian_filter(H * spacing**3 / h**3, PERF_SIGMA / h, mode="constant")
    rim = rim_height_median(q, top)
    ang = (np.arange(PERF_BINS) + 0.5) / PERF_BINS * 2 * np.pi - np.pi
    rr = np.arange(0.006, R_MAX, h)
    out = []
    for z0 in np.arange(floor + 0.010, rim - below_rim - band + 1e-9, band):
        zs = np.arange(z0, z0 + band, h)
        A, R, Z = np.meshgrid(ang, rr, zs, indexing="ij")
        pts = np.stack([R * np.cos(A), R * np.sin(A), Z + top])
        idx = (pts - lo[:, None, None, None]) / h - 0.5
        f = map_coordinates(F, idx.reshape(3, -1), order=1).reshape(A.shape)
        hole = f.max(axis=1).min(axis=1) < PERF_ISO  # a sector is a hole if any height in the band has no surface
        run, best = 0, 0
        for e in np.concatenate([hole, hole]):
            run = run + 1 if e else 0
            best = max(best, run)
        out.append({"z_mm": (z0 + band / 2) * 1e3, "gap_deg": min(best, PERF_BINS) * 360.0 / PERF_BINS,
                    "hole_frac": float(hole.mean())})
    if not out:
        return {"gap_deg": None, "hole_frac": None, "bands": []}
    return {"gap_deg": max(b["gap_deg"] for b in out), "hole_frac": max(b["hole_frac"] for b in out), "bands": out}


def _solid_field(q, top, spacing):
    from scipy.ndimage import gaussian_filter

    h = 0.5 * spacing
    lo = np.array([-R_MAX, -R_MAX, top - 0.004])
    nb = np.ceil((np.array([R_MAX, R_MAX, top + 0.16]) - lo) / h).astype(int)
    H, _ = np.histogramdd(q, bins=nb, range=list(zip(lo, lo + nb * h)))
    return gaussian_filter(H * spacing**3 / h**3, PERF_SIGMA / h, mode="constant"), lo, h


def rim_profile(q, top, spacing, depth=0.010, skip=0.002):
    """The rim seen as the render shows it. Per 5 degree sector, the rim height is the highest point where the
    smoothed solid fraction reaches 0.4 (the rendered surface). Returns the standard deviation and the peak-to-peak
    of the 72 rim heights [mm], and the largest run of hole sectors [deg] in the top band, from 10 mm below the
    median rim height to 2 mm below it (a sector is a hole if any height in the band forms no surface)."""
    from scipy.ndimage import map_coordinates

    F, lo, h = _solid_field(q, top, spacing)
    ang = (np.arange(PERF_BINS) + 0.5) / PERF_BINS * 2 * np.pi - np.pi
    rr = np.arange(0.006, R_MAX, h)
    zs = np.arange(0.0, 0.155, h)
    A, R, Z = np.meshgrid(ang, rr, zs, indexing="ij")
    idx = (np.stack([R * np.cos(A), R * np.sin(A), Z + top]) - lo[:, None, None, None]) / h - 0.5
    f = map_coordinates(F, idx.reshape(3, -1), order=1).reshape(A.shape).max(axis=1)  # sector x height
    solid = f >= PERF_ISO
    tops = np.array([zs[np.nonzero(c)[0].max()] if c.any() else np.nan for c in solid]) * 1e3
    med = np.nanmedian(tops)
    band = (zs * 1e3 >= med - depth * 1e3) & (zs * 1e3 <= med - skip * 1e3)
    hole = ~solid[:, band].all(axis=1)
    run, best = 0, 0
    for e in np.concatenate([hole, hole]):
        run = run + 1 if e else 0
        best = max(best, run)
    return {"rim_sd_mm": float(np.nanstd(tops)), "rim_p2p_mm": float(np.nanmax(tops) - np.nanmin(tops)),
            "rim_med_mm": float(med), "rim_min_mm": float(np.nanmin(tops)),
            "top_gap_deg": min(best, PERF_BINS) * 360.0 / PERF_BINS}


def pot_metrics(q, top, spacing, floor=0.010):
    q = q[q[:, 2] > top + PARK_Z + 0.05]  # leave out removed (trimmed) clay
    th = thick_stats(q, top, floor)
    ro, rmean = runout(q, top, 0.015, 0.045, core=True)
    return {"rim_mm": rim_height(q, top) * 1e3, "rim_median_mm": rim_height_median(q, top) * 1e3,
            "thick": th, "circ_thick_std_mm": circ_thickness_std(q, top),
            "skirt": skirt_fraction(q, top, floor), "outer_sheet": outer_sheet_fraction(q, top, floor),
            "flare_mm": flare(q, top), "runout_mm": None if ro is None else ro * 1e3, "r_outer_mm": None if rmean is None else rmean * 1e3,
            "com_off_mm": com_offset(q, top) * 1e3, "detached": detached_fraction(q, top, spacing),
            "off_wheel": float(1.0 - on_wheel(q, top).mean()), "floor_mm": floor_thickness(q, top) * 1e3,
            "perforation": {k: v for k, v in perforation(q, top, spacing, floor).items() if k != "bands"},
            "rim_profile": rim_profile(q, top, spacing)}


OFF_CENTRE_MM = 2.0
# lift: the floor (5th percentile height of the clay within 15 mm of the axis) more than this above the wheel
# during a pull. The floors stay at 0.9 to 1.1 mm in good pulls; the lifted pots of medium_pull14 left the wheel
LIFT_MM = 3.0


def floor_level(q, top, r_max=0.015):
    r, z = _rz(q, top)
    s = (r < r_max) & (z > -0.005)
    return float(np.percentile(z[s], 5)) if s.sum() > 20 else None


def judge(stages, twists):
    """Failure flags and headline numbers from the per-stage metrics and the twist per pull."""
    # the pot is judged before the finishing tools (rim and base trim), so trimming cannot hide a bad pull; the
    # finished pot is reported separately (summary.stages.final)
    fin = stages.get("pre_finish", stages["final"])
    th = fin["thick"]
    tw = [abs(v) for v in twists.values() if v is not None]
    pull_rims = [stages[k]["rim_mm"] for k in sorted(stages) if k.startswith("after") and "rim" not in k]
    failures = {
        "torn_or_lost": bool(fin["detached"] > 0.01), "clay_lost_frac": fin["detached"],
        "twisted": bool(tw and max(tw) > 45.0),
        "collapsed": bool(len(pull_rims) >= 2 and pull_rims[-1] < pull_rims[-2] - 5.0) or bool(th["mean"] is None),
        # off centre: the centre of mass of the pot more than 2 mm from the axis (a pure offset e gives a runout of 2 e,
        # so this is the earlier 4 mm runout limit). The runout itself also measures out-of-roundness: at full
        # resolution a pot with its centre of mass 0.3 mm from the axis showed 4.5 mm runout, so it is reported but
        # not used as a failure
        "off_centre": bool(fin.get("com_off_mm", 99.0) > OFF_CENTRE_MM),
        # holes: the wall does not form a surface over more than PERF_GAP_DEG of a band (perforation())
        "perforated": bool((fin.get("perforation") or {}).get("gap_deg") is not None
                           and fin["perforation"]["gap_deg"] > PERF_GAP_DEG)}
    headline = {"rim_mm": fin["rim_median_mm"], "wall_mean_mm": th["mean"], "wall_std_mm": th["std"],
                "wall_cv": th["cv"], "circ_std_mm": fin["circ_thick_std_mm"], "runout_mm": fin["runout_mm"],
                "skirt": fin["skirt"], "outer_sheet": fin["outer_sheet"], "flare_mm": fin["flare_mm"],
                "clay_lost": fin["detached"], "twist_max_deg": max(tw) if tw else None,
                "perf_gap_deg": (fin.get("perforation") or {}).get("gap_deg"),
                "perf_hole_frac": (fin.get("perforation") or {}).get("hole_frac"),
                **{k: (fin.get("rim_profile") or {}).get(k) for k in ("rim_sd_mm", "rim_p2p_mm", "top_gap_deg")}}
    return failures, headline
