"""Bayesian optimisation of the wall pulls over force set-points (README, "Bayesian optimisation").

Each evaluation restarts from the opened lump of a force-controlled episode at the chosen resolution and runs pull 1,
rim, pull 2, rim (configs/bo_<res>.yaml) in a subprocess. The BO runs at full resolution: at fast and at medium
resolution the clay tolerated a 10 N pinch that tore the wall at full resolution, so their rankings do not carry
over (an unpublished development script, an unpublished resolution check). The order is: the hand-tuned parameters twice
(the second run measures the run-to-run noise), a scrambled Sobol start, then GP-BO with expected improvement times
the probability of success. Evaluations run one at a time by default, and one that runs longer than --timeout
(2 h) is stopped and counted as a failure ("timeout"). Every evaluation is appended to results/bo_gap3/evals.csv (CSV below); a restart continues after the last finished row.

  python -u scripts/run/run_bo.py --res full --n-sobol 4 --n-total 16 --parallel 2 > logs/bo.log 2>&1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pottery_hand.evaluation import bo  # noqa: E402

warnings.filterwarnings("ignore")

CSV = os.path.join(ROOT, "results", "bo_gap3", "evals.csv")
EVAL_DIR = os.path.join(ROOT, "out", "bo_gap3", "evals")
RES = {"fast": ("out/fast", "start_opened.npz"), "medium": ("out/dev_force/medium_opened", "start_opened_medium.npz"),
       "full": ("out/full_finish", "start_opened_full_v3.npz"),
       # the gap BO: the opened lump of the medium episode with the defaults of 12-17 (brace, seal, new clay)
       "medium_gap": ("out/diag/medium_defaults1217", "start_opened_medium_gap.npz")}
COLS = (["idx", "stage"] + bo.NAMES + ["objective", "failure", "rim_mm", "wall_mean_mm", "wall_std_mm", "wall_min_mm",
         "flare_mm", "twist_max_deg", "outer_sheet", "skirt", "clay_lost", "runout_mm", "F_pull1_L", "F_pull1_R",
         "F_pull2_L", "F_pull2_R", "Ftrack_pull1", "Ftrack_pull2", "err_rms_pull1", "err_rms_pull2",
         "d_hands_min_mm", "d_wheel_min_mm", "floor_max_mm", "com_final_mm", "com_pre_mm", "off_centre", "rim_final_mm", "pred_mean", "pred_sd", "ei", "p_success", "wall_time_s"]
        + [f"pen_{k}" for k in bo.TOL] + ["J_v1", "perf_gap_deg"])


def save_start(res):
    """The opened lump of the episode at this resolution, saved once as the start of every evaluation."""
    src, name = RES[res]
    dst = os.path.join(ROOT, "out", "bo", name)
    if os.path.exists(dst):
        return
    d = np.load(os.path.join(ROOT, src, "marks.npz"), allow_pickle=True)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez(dst, opened=d["opened"])


def read_rows():
    if not os.path.exists(CSV):
        return []
    with open(CSV) as f:
        return list(csv.DictReader(f))


def append_row(row):
    new = not os.path.exists(CSV)
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        if new:
            w.writeheader()
        w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in COLS})


def launch(i, x, res):
    out = os.path.join(EVAL_DIR, f"e{i:03d}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump(dict(zip(bo.NAMES, map(float, x))), f)
    if os.path.exists(os.path.join(out, "metrics.json")):  # finished before a crash of this driver
        return out, None
    pid = running_pid(out)
    if pid is not None:  # still running after a restart of this driver: wait for it instead of starting it again
        return out, Adopted(pid)
    cmd = [sys.executable, "-u", os.path.join(ROOT, "scripts", "run", "run_episode.py"), "--config",
           os.path.join(ROOT, "configs", f"bo_{res}.yaml"), "--out", out, "--no-render", "--set"] + bo.overrides(x)
    logf = open(os.path.join(out, "run.log"), "w")
    return out, subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)


def running_pid(out):
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                cmd = open(f"/proc/{d}/cmdline", "rb").read().decode(errors="ignore")
            except OSError:
                continue
            if "run_episode.py" in cmd and out in cmd:
                return int(d)
    return None


class Adopted:
    """An evaluation started by an earlier driver, waited for by polling its process."""

    def __init__(self, pid):
        self.pid = pid

    def wait(self, timeout=None):
        t0 = time.time()
        while os.path.exists(f"/proc/{self.pid}"):
            if timeout is not None and time.time() - t0 > timeout:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(10)

    def kill(self):
        try:
            os.kill(self.pid, 9)
        except OSError:
            pass


def collect(i, stage, x, out, info, t0, timed_out=False):
    path = os.path.join(out, "metrics.json")
    row = {"idx": i, "stage": stage, **{n: round(float(v), 4) for n, v in zip(bo.NAMES, x)}, **(info or {})}
    if os.path.exists(path):
        with open(path) as f:
            s = json.load(f)["summary"]
        J, fail, m = bo.evaluate(s, skip=("off_centre",))
        row.update(m)
        row["wall_time_s"] = round(s.get("wall_clock_total_s", time.time() - t0), 1)
    else:
        # a run that exceeds the wall-time limit is stopped and counted as a failure
        J, fail = bo.J_FAIL, "timeout" if timed_out else "crash"
        row["wall_time_s"] = round(time.time() - t0, 1)
    row["objective"], row["failure"] = round(J, 3), fail
    for k in ("rim_mm", "wall_mean_mm", "wall_std_mm", "wall_min_mm", "flare_mm", "twist_max_deg", "runout_mm",
              "F_pull1_L", "F_pull1_R", "F_pull2_L", "F_pull2_R", "pred_mean", "pred_sd", *[f"pen_{k}" for k in bo.TOL]):
        if isinstance(row.get(k), float):
            row[k] = round(row[k], 3)
    append_row(row)
    print(f"e{i:03d} {stage:8s} x={np.round(x, 2).tolist()} J={J:.2f} fail={fail or '-'} "
          f"rim={row.get('rim_mm')} wall_std={row.get('wall_std_mm')} flare={row.get('flare_mm')} "
          f"twist={row.get('twist_max_deg')} t={row['wall_time_s']} s", flush=True)


def data(rows):
    X = np.array([[float(r[n]) for n in bo.NAMES] for r in rows])
    y = np.array([float(r["objective"]) for r in rows])
    ok = np.array([r["failure"] == "" for r in rows])
    return X, y, ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-sobol", type=int, default=8)
    p.add_argument("--n-total", type=int, default=24)
    p.add_argument("--parallel", type=int, default=1, help="evaluations run at the same time on the GPU")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--res", default="full", choices=sorted(RES))
    p.add_argument("--local", nargs="*", default=[],
                   help="fixed points F1,F2,rise for the last evaluations (stage local), e.g. near the chosen point")
    p.add_argument("--timeout", type=float, default=7200.0, help="wall-time limit of one evaluation [s]")
    a = p.parse_args()
    save_start(a.res)
    S = bo.sobol(a.n_sobol, a.seed)
    plan = [("baseline", bo.BASE), ("repeat", bo.BASE)] + [("sobol", bo.from_unit(u)) for u in S]
    while True:
        rows = read_rows()
        n = len(rows)
        # rows of the resolution check (stage "check") are observations but not part of the plan
        n_plan = sum(r["stage"] != "check" for r in rows)
        if n >= a.n_total:
            break
        batch = []
        while n_plan + len(batch) < len(plan) and n + len(batch) < a.n_total and len(batch) < a.parallel:
            st, x = plan[n_plan + len(batch)]
            batch.append((st, x, None))
        n_local = len(a.local)
        if not batch and n_local and n >= a.n_total - n_local:
            x = np.array([float(v) for v in a.local[n - (a.n_total - n_local)].split(",")])
            batch.append(("local", x, None))
        if not batch:  # GP-BO, a batch by the kriging believer (pending points get the GP mean as their value)
            X, y, ok = data(rows)
            U = bo.to_unit(X)
            for b in range(min(a.parallel, a.n_total - n)):
                u, info = bo.propose(U, y, ok, seed=a.seed + n + b)
                print(f"proposal {n + b}: {np.round(bo.from_unit(u), 2).tolist()} {info}", flush=True)
                batch.append(("bo", bo.from_unit(u), {k: info[k] for k in ("ei", "p_success", "pred_mean", "pred_sd")}))
                U, y, ok = np.vstack([U, u]), np.append(y, info["pred_mean"]), np.append(ok, True)
        t0 = time.time()
        procs = [(n + j, st, x, info, *launch(n + j, x, a.res)) for j, (st, x, info) in enumerate(batch)]
        for i, st, x, info, out, pr in procs:
            timed_out = False
            if pr is not None:
                try:
                    pr.wait(timeout=max(1.0, a.timeout - (time.time() - t0)))
                except subprocess.TimeoutExpired:
                    pr.kill()
                    pr.wait()
                    timed_out = True
            collect(i, st, x, out, info, t0, timed_out)
    rows = read_rows()
    X, y, ok = data(rows)
    j = int(np.argmax(np.where(ok, y, -np.inf)))
    print("best", rows[j]["idx"], dict(zip(bo.NAMES, X[j])), "J", y[j], flush=True)


if __name__ == "__main__":
    main()
