# pottery-hand

English | [日本語](README.ja.md)

Two Shadow Hands throw a clay pot on a potter's wheel in the Newton 1.9.0 physics engine. The hands knead a lump of
clay on a spinning wheel (cone it up and press it down, three times), centre it, seal its foot, cone it, open it, pull the wall up three times, press the rim after each
pull and trim the pot. The clay is an elastoplastic continuum simulated with the implicit material point method
(MPM). The aim is to reproduce a potter's skill with a soft material using multi-finger hands, to read it out as
numbers (forces, gaps, speeds) and to judge it by measurable results (rim height from a fixed clay mass, wall
thickness uniformity, failures).

[![Video](https://img.youtube.com/vi/NUMpKmZv6co/maxresdefault.jpg)](https://youtu.be/NUMpKmZv6co)

Video: https://youtu.be/NUMpKmZv6co

## Results

One episode starts from a cylindrical lump (radius 46 mm, height 34 mm, 0.44 kg) on a wheel turning at 90 rpm.
The knead, centring, sealing, coning and opening are force controlled. The pulls command the gap between the
fingers by position, and the force only detects touch, caps the pinch and ends a pull on lost contact. The final
procedure uses the full setting (114,642 particles, 1.25 mm spacing), the `tactile_wrist` sensor and the pull gap
floors and rise speed chosen by Bayesian optimisation. The knead squeezes the lump into a pointed
column with palms tilted inward by 0.25 rad and presses it down, three times. The centring after it uses upright
palms, and each pull opens its gap by 4 mm over the last 20 mm below the rim. It was run with the lump on the wheel
axis and with the lump placed 5 mm off the axis. Runs without the knead are shown for comparison.

| | on the axis | 5 mm off | on the axis, no knead | 5 mm off, no knead |
|---|---|---|---|---|
| centre of mass off the axis before finishing [mm] | 0.65 | 0.42 | 0.06 | 3.2 |
| rim height before finishing (median) [mm] | 87.7 | 84.3 | 89.1 | 92.7 |
| rim height difference before finishing [mm] | 4.4 | 3.1 | 2.5 | 25.0 |
| wall thickness [mm] | 7.94 ± 1.05 | 7.89 ± 0.98 | 7.62 ± 0.70 | 8.95 ± 1.79 |
| clay lost | 0.53 % | 0.05 % | 0.41 % | 0.88 % |
| objective J | 59.3 | 60.8 | 67.5 | 24.1 |
| failure flags | none | none | none | off centre |

The objective J is the rim height before finishing minus penalties for wall unevenness, the difference between the
mean wall and 6 mm, flare, twist, the outer sheet, lost clay and rim spread (`src/pottery_hand/evaluation/bo.py`).
The configurations of the two final full-resolution runs are `configs/final/e008_knead_easerim_axis_full.json` and
`configs/final/e008_knead_easerim_off5_full.json`. The other files in `configs/final/` are the earlier versions that
are compared with (`e008_axis_full.json` is the run without the knead).

At medium resolution the final procedure succeeded with the lump 0 and 5 mm off the axis, and in one of two runs
at 10 mm. Up to 15 mm the knead still brought the lump onto the axis, but in the failed runs the outer fingers
peeled skin off the wall in a pull and more than 1 % of the clay was lost, so the procedure is reliable up to 5 mm.

## Limitations

- The wall is about 7.9 mm thick, thicker than the 5 to 7 mm of real wheel throwing, and the surface stays wavy
  (rim height difference 3 to 4 mm, wall thickness standard deviation about 1 mm).
- The particle spacing is 1.25 mm and the grid spacing 2.5 mm, so an 8 mm wall spans about three grid cells. The
  clay model is rate independent von Mises plasticity with a tensile cap, with no hardening, viscosity or water.
- The controller reads forces from the modelled sensors, but it takes the shape of the clay (rim height, wall radii,
  the centring stop and the known offset) directly from the particles. A real robot would need a camera or a range
  sensor for these.
- The hands are kinematic, with no arm, no motor dynamics and no torque limits. The wheel speed does not drop under
  load. An episode of about 215 s takes 3 to 4 h to compute.

## Requirements

- An NVIDIA GPU with a CUDA driver. The runs here used an RTX 5070 Laptop GPU (8 GB, driver 591.86) under WSL2
  (Ubuntu). Each final episode took about 3 h.
- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the pinned packages (Newton 1.9.0, NVIDIA
  Warp 1.20.1, NumPy, SciPy, Matplotlib, trimesh, PyYAML, scikit-learn, pyglet) from `pyproject.toml` and `uv.lock`.
- `ffmpeg` on the path, for the rendered videos.

## Installation

```bash
# install uv if it is not there yet (see the uv documentation for other methods)
curl -LsSf https://astral.sh/uv/install.sh | sh
# ffmpeg, e.g. on Ubuntu
sudo apt install ffmpeg

git clone https://github.com/tomomimu12345/pottery-hand.git
cd pottery-hand
uv sync                      # creates .venv with Python 3.12 and the locked packages
uv run python -c "import warp as wp; wp.init(); print(wp.get_cuda_devices())"   # the GPU must be listed
```

All commands below are run from the repository root with `uv run`, which uses that environment.

## Running an episode

Run from the repository root. Each run writes `metrics.json` (parameters and summary), `log.json` (one record per
frame), particle snapshots and a rendered video into its output folder.

```bash
mkdir -p logs
# the two final episodes (the chosen BO point with the knead), lump on the axis and 5 mm off it
uv run python -u scripts/run/run_episode.py --config configs/final/e008_knead_easerim_axis_full.json \
    --out out/transfer/e008_knead_easerim_axis_full > logs/e008_knead_easerim_axis_full.log 2>&1
uv run python -u scripts/run/run_episode.py --config configs/final/e008_knead_easerim_off5_full.json \
    --out out/transfer/e008_knead_easerim_off5_full > logs/e008_knead_easerim_off5_full.log 2>&1
uv run python scripts/run/summarize_episode.py out/transfer/e008_knead_easerim_axis_full   # the numbers in the results table

# a shorter check of the final procedure at medium resolution (41,173 particles, 2 to 3 h),
# with the particle spacing overridden from the command line
uv run python -u scripts/run/run_episode.py --config configs/final/e008_knead_easerim_axis_full.json \
    --out out/check_medium --set clay.spacing=0.00175 clay.voxel=0.0035 > logs/check_medium.log 2>&1
uv run python scripts/run/summarize_episode.py out/check_medium
```

Every parameter and its default is in `src/pottery_hand/config.py`. A YAML file may name a `base:` file and
override part of it, and `--set key=value` overrides single keys.

## Running the Bayesian optimisation

The BO searches the three pull gap floors and the rise speed (`bo.SPACE` in `src/pottery_hand/evaluation/bo.py`). Each
evaluation restarts from the opened lump of a medium-resolution episode and runs the three pulls, the rim presses
and the finishing cuts (`configs/bo_medium_gap.yaml`, about 55 min each). `run_bo.py --res medium_gap` takes that
lump from `out/diag/medium_defaults1217/marks.npz`, so run a medium episode there first. The published search used
a lump 5 mm off the axis.

```bash
uv run python -u scripts/run/run_episode.py --config configs/medium.yaml --out out/diag/medium_defaults1217 \
    --set clay.offset=0.005 --no-render
uv run python -u scripts/run/run_bo.py --res medium_gap --n-sobol 5 --n-total 15 > logs/bo_gap3.log 2>&1
```

Evaluations are appended to `results/bo_gap3/evals.csv`, and a restart continues after the last finished row.

## Layout

| Path | What |
|---|---|
| `src/pottery_hand/` | the package entry points: `episode.py` (the run loop, force sensing and logging, snapshots), `config.py` (all parameters and their defaults), `render.py` (smooth clay surface with the hands) |
| `src/pottery_hand/sim/` | building the scene: `scene.py` (wheel, clay, tools, solver), `hands.py` (Shadow Hand loading, kinematics, placement), `geometry.py` (quaternions and shape samples), `separation.py` (hand-hand and hand-wheel clearance) |
| `src/pottery_hand/control/` | moving the hands: `phases.py` (force-controlled knead, centring, coning, opening, pulls, rim), `phases_position.py` (the earlier scripted paths), `timeline.py` (motion segments and the admittance controllers) |
| `src/pottery_hand/evaluation/` | judging the pot: `metrics.py` (shape and failure measures), `bo.py` (search spaces, objective, GP and choice) |
| `configs/` | `full.yaml` (main episode), `medium.yaml` and `fast.yaml` (coarser particles, for development; `fast.yaml` is too coarse to finish the pot), `bo_*.yaml` (BO restarts), `final/` (the resolved configurations of the final runs) |
| `scripts/run/` | run an episode or the BO, render episodes and turntables, summarise and recompute metrics |
| `third_party/shadow_hand/` | the MuJoCo Menagerie Shadow Hand model, unchanged |

Generated outputs go to `out/`, `logs/` and `results/`, which are not part of the repository.

## License and credits

The code is released under the Apache License 2.0 (`LICENSE`). The Shadow Hand model in `third_party/shadow_hand/`
comes from MuJoCo Menagerie and keeps its own Apache-2.0 license. `THIRD_PARTY.md` lists the model and the
libraries used.
