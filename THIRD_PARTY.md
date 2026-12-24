# Third-party material

| What | Where in this repo | Source | Version | License |
|---|---|---|---|---|
| Shadow Hand E3M5 model (MJCF, meshes), left and right | `third_party/shadow_hand/` | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/shadow_hand), originally from [Shadow Robot Company](https://www.shadowrobot.com/) | menagerie commit `526cc497b73413ecd990200b926be9357c6e6b26` (2026-12-03) | Apache-2.0 (`third_party/shadow_hand/LICENSE`) |

The Shadow Hand folder is copied unchanged. The code loads `left_hand.xml` and `right_hand.xml` directly.

Libraries used but not included:

| Library | Use | License |
|---|---|---|
| Newton 1.9.0 (Linux Foundation project; NVIDIA, Google DeepMind, Disney Research) | MJCF loading, kinematics, implicit MPM solver | Apache-2.0 |
| MuJoCo Warp 4.1.0 | installed as a Newton dependency | Apache-2.0 |
| NVIDIA Warp 1.20.1 | GPU kernels, marching cubes | Apache-2.0 |
| NumPy, SciPy, Matplotlib | arrays, rotations, connected components, Sobol points, images | BSD-style |
| scikit-learn 1.10.0 | Gaussian-process regressor and classifier for the Bayesian optimisation | BSD-3-Clause |
| trimesh | surface smoothing for rendering | MIT |
| PyYAML | parameter files | MIT |
| FFmpeg (command line) | video encoding | LGPL/GPL |
