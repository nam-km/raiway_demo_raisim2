# Raiway demo on RaiSim2

The Raiway wheel-legged robot's parkour experts, trained in RaiSim2 (`raisimGymForSegway`, `raiway_parkour_experts`),
running on RaiSim2 itself with the training physics, contacts and voxel scan. Each expert crosses one obstacle:
*jumpup* steps up onto a box, *gap* jumps a gap, *jumpdown* steps down off a box, *crawl* lies back to pass under a
slab. It comes in two forms built from the same controller code:

- **Browser page** — RaiSim and the experts compiled to WebAssembly, nothing to install:
  <https://nam-km.github.io/raiway_demo_raisim2/voxel_expert/> (recent Chrome or Edge; on Linux enable
  `chrome://flags/#enable-unsafe-webgpu` and `#enable-vulkan`). Its *Terrain page* button, atop the panel, goes to
  the main page, <https://nam-km.github.io/raiway_demo_raisim2/>, where the perceptive policy drives over stairs,
  steps, holes and hurdles.
- **Native server** — a `RaisimServer` program viewed with `rayrai_tcp_viewer` or the RaiSim browser viewer.

## Scenes

The *Scene* choice (page panel, server slider, `--headless <task>`) picks the expert and its obstacle. The scene is
that expert's training course without neighbouring levels: the near floor, an edge 1.5 m ahead of the spawn (training
spawns 0.5–2.5 m before it), the obstacle and the far floor; a gap is a pit 1.5 m deep, and a slab spans the course
1.25 m long (the middle of training's 0.5–2 m) up to a 3 m top. The size slider sets the obstacle in metres over
training's range, difficulty r from 0 to the run's `course.ceiling_cap`: box height r (0–1 m), gap width 0.05 + 1.6 r
(0.05–3.25 m), drop height r (0–1 m), slab clearance 2.1 − 1.5 r (2.1–0.6 m; at 2.1 m the scan's 2 m clip reads it
open). The page also takes it from the URL, e.g. `?scene=jumpup&h=0.4`, `?scene=gap&w=1.2`, `?scene=jumpdown&h=0.6`,
`?scene=crawl&h=0.9`.

The expert follows training's goal command toward a goal 1 m past the obstacle (green sphere): its velocity (at most
1 m/s) slows inside 1 m of the goal and its yaw rate turns toward it. Reaching the goal with both wheels down (for
crawl, upright again) restarts the scene after 2 s, as does no goal within 10 s.

A fall restarts after 1 s, as do R, *Reset* and a new size or scene. A fall is contact with anything other than a
wheel or the slab, a self-collision, a hip or knee within 0.05 rad of its URDF limit, tilt past 60° (for crawl a roll
past 0.8 rad, as it may pitch freely), or a wheel 0.3 m below the floor it may run on (training's pit fall). The
experts read training's two-layer voxel scan without its noise: four lines along the yaw heading through the base,
under the nominal tire centres and a third of the way in (±0.298 m and ±0.099 m, from the URDF's standing pose), and
per point the base height over the floor along gravity and the clearance up to a ceiling; orange spheres show it once
the page's *Height scan* box is ticked. They drive EM-MOR actuators at the 78 N·m effort they trained with, on the
56 V bottom of training's 56–63 V bus band as its test mode does, and on 0.65 restitution (training's `coeff_default`;
the page offers 0 to 0.65). The page also shows the command, the measured body velocity, the real-time factor, hip,
knee and wheel velocity and torque over the last 5 s, and over the last 2 s the requested PD torque against the
running expert's operating region, built from its policy file as training builds it: a TQ RoboDrive ILM 115x25
(star-serial: 0.281 N·m/A, 0.14 Ω) behind a 7.15:1 reducer, capped at the effort (10.9 N·m at the motor, the top of
training's per-episode motor strength draw of 0.95–1), solid at 56 V, dashed at 63 V and red where the request lies
outside the 56 V region.

```bash
./build/raiway_demo --headless gap 20 1.5   # task seconds [size m]: prints each goal and fall, then the count
```

## Browser page

Needs Emscripten **4.0.0** (the version the RaiSim WebAssembly SDK is built with):

```bash
git clone https://github.com/emscripten-core/emsdk.git && emsdk/emsdk install 4.0.0 && emsdk/emsdk activate 4.0.0
source emsdk/emsdk_env.sh
web/build_site.sh                    # downloads webassembly-sdk-2.21.0 into build-web/ unless RAISIM_WASM_SDK is set
python3 build-web/webassembly-sdk-2.21.0/share/rayrai/web/serve.py --directory build-web/site   # http://localhost:8000
```

`main`'s Pages workflow (`.github/workflows/pages.yml`, Pages source "GitHub Actions") builds this branch's page into
`/voxel_expert/` of the site on every push to `main` or when run by hand. A push here starts that workflow
(`.github/workflows/redeploy.yml`), so the page follows this branch a few minutes later. The page needs cross-origin
isolation, which the SDK's `isolation-worker.js` provides on GitHub Pages.

The SDK's license (`build-web/site/raisim-license.txt`) lets academic users distribute programs built with it, for
academic purposes only, and requires the notice the page shows; the SDK itself is never committed or published.

## Native server

Needs raisim2Lib next to this directory (or `-DRAISIM2LIB_DIR`), a C++20 compiler (g++-10 is picked when present),
CMake 3.18 and the RaiSim activation file in `~/.raisim`; libX11 is optional and gives the held-key control.

```bash
cmake -S . -B build && cmake --build build -j8
./run.sh                          # server + browser viewer, opens the page; arguments go to the server
./build/raiway_demo --lan         # serve viewers and keys from other computers (--port, --key-port)
python3 web/keys.py <host>        # send this computer's held keys to a server elsewhere (pip install pynput)
```

`web/serve_viewer.py` serves the browser viewer of raisim2Lib's `webassembly-<version>.zip` (unzipped next to this
repository) with the robot's files preloaded, so the meshes show; pages from `localhost` can reach a server.

## Policies

`rsc/raiway`'s URDF, `raiway.rscene` and meshes come from `sim2sim/export_raisim2_demo.py` of `raisimGymForSegway`
(branch `raiway_perceptive_mixed_emergent`); do not edit them by hand. The script also writes a terrain policy into
`policies/` and `policies.txt`, which this branch does not use: delete them.

The experts live in `experts/<task>/policy.txt` (format 3: the command inside the observation, the
estimator over six proprioceptive frames unless the actor was trained with `--no_est`, effort, actuator with training's bus band, material,
goal law and lie-back limits). Re-export one with the training conda env's python:

```bash
python tools/export_expert.py -w <RUN>/full_N.pt                         # a run of raiway_parkour_experts (has git_info.txt)
python tools/export_expert.py -w <WARM>/full_N.pt --env_cfg <cfg.yaml>   # a checkpoint whose cfg predates the env, e.g. warm_gap
```

jumpup, gap and jumpdown are the `--no_est` runs (actor input 454) of `raiway_parkour_experts` d76f541d: jumpup
full_16000, gap full_10500 (the best of 9000–11000 over the training widths) and jumpdown full_5000. crawl is
full_6500 (the best in evaluation) of the `--no_est` run 2026-12-05-6006-crawl-no_est, trained on
`raiway_parkour_crawl` b7c8a721, since merged into `raiway_parkour_experts`. A run is exported with:

```bash
python tools/export_expert.py -w ../raisimGymForSegway/raisimGymForSegway/data/raiway_parkour_experts/2026-12-05-6006-gap-no_est/full_10500.pt
```

The task comes from the run's cfg. `--env_cfg` names the training `cfg.yaml` (tasks block folded for the task) that
gives the time steps, actuator, materials and goal law. Then `[TASKS="jumpup gap jumpdown crawl"] tools/parity.sh
<training repo> <data dir> [env cfg] [python]` (the training repo at the runs' commit, e.g. a worktree of d76f541d;
the data dir holds the runs named on each file's `checkpoint` line, for all four
`raisimGymForSegway/data/raiway_parkour_experts`) rolls each exported expert out in the training env through its
python module, with every randomization and neighbouring level off. It replays the states through the demo's
controller and fails if the normalized observation, estimate (with an estimator) or action differ by more than 1e-3.
It also prints how far the demo's own physics drifts from training's.

## Code

- `src/raiway_core.hpp` — the experts' obstacles, policy loading and the controller: the deployed part of
  `SegwayController.hpp` and `Environment.hpp` (observation, voxel scan, goal law, estimator history, PD at 2.5 ms
  substeps through the EM-MOR actuators, resets, handover, `cfg.yaml` material defaults, no randomization).
- `tools/` — the experts' export, the parity test against the training env and `raiway_core_test`, controller checks
  that need no training env.
- `src/raiway_web.cpp` — the browser page: Rayrai rendering, ImGui panel, keys.
- `src/raiway_demo.cpp` — the native server, remote keys and `--headless`.
