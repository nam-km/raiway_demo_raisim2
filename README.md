# Raiway demo on RaiSim2

The Raiway wheel-legged perceptive policy, trained in RaiSim2 (`raisimGymForSegway`), running on RaiSim2 itself, with
the training physics, contacts and height map. It comes in two forms built from the same controller code:

- **Browser page** — RaiSim and the policy compiled to WebAssembly, nothing to install:
  <https://nam-km.github.io/raiway_demo_raisim2/> (recent Chrome or Edge; on Linux enable
  `chrome://flags/#enable-unsafe-webgpu` and `#enable-vulkan`).
- **Native server** — a `RaisimServer` program viewed with `rayrai_tcp_viewer` or the RaiSim browser viewer.

The MuJoCo sibling, `raiway_demo_mujoco`, runs the same policies in MuJoCo.

## Controls

Velocity command sliders (vx ±1.5 m/s, wz ±2 rad/s), terrain (flat, stairs, steps, holes, hurdles) and level, policy,
reset; the page also sets the restitution of every contact, 0 to 0.5 (default 0.5, training's `coeff_default`, with
its 0.1 m/s threshold; training draws it per episode from 0.2 to 0.5). Holding ↑/↓ or W/S drives at the key forward speed (default 1.5 m/s), ←/→ or A/D turns at the key yaw rate (default 1.0 rad/s); releasing returns to
the sliders; R resets. A fall (a contact other than wheels and shanks, or tilt past 60°) resets after a second,
leaving the map at once. Orange spheres are the actor's height scan, hidden until the page's *Height scan* box is ticked; the page's
bottom-left corner names the running policy. The page also shows the command, the measured body velocity, the
real-time factor and, like the MuJoCo demo, hip, knee and wheel velocity and torque over the last 5 s. Over the last
2 s it plots the requested PD torque against the motor operating region (EM-MOR) of Raiway's actuators, in red where
the request lies outside it: a TQ RoboDrive ILM 115x25 (star-serial: 0.281 N·m/A, 0.14 Ω, 12.7 N·m peak) behind a
7.15:1 reducer on the 57–65 V bus of a 16s pack. Its peak, 91 N·m, and its no-load speed at 57.6 V, 25 rad/s, are the
URDF's limits. The region is drawn only; the simulation keeps the URDF's 90 N·m clip, as in training, so the applied
torque never leaves it and only the request shows what the motors could not give.

## Parkour experts

The *Scene* choice (page panel, server slider, `--headless <task>`) swaps the terrain for one obstacle and the expert of
`raiway_parkour_crawl` trained for it: *jumpup* steps up onto a box, *gap* jumps a gap, *jumpdown* steps down off a box.
The scene is that expert's training course without neighbouring levels: the near floor, an edge 1.5 m ahead of the
spawn (training spawns 0.5–2.5 m before it), the obstacle and the far floor; a gap is a pit 1.5 m deep. The slider sets
the obstacle in metres over training's range, difficulty r from 0 to the run's `course.ceiling_cap`: box height r
(0–1 m), gap width 0.05 + 1.6 r (0.05–3.25 m), drop height r (0–1 m). The page also takes it from the URL, e.g.
`?scene=jumpup&h=0.4`, `?scene=gap&w=1.2`, `?scene=jumpdown&h=0.6`. The expert follows training's goal command toward a
goal 1 m past the obstacle: its velocity (at most 1 m/s) slows inside 1 m of the goal and its yaw rate turns toward it.
Reaching the goal with both wheels down restarts the scene after 2 s, as does a fall after 1 s, no goal within 10 s, or
a new size. The experts read training's two-layer voxel scan without its noise: four lines along the yaw heading
through the base, under the nominal tire centres and a third of the way in (±0.298 m and ±0.099 m, from the URDF's
standing pose), and per point the base height over the floor along gravity and the clearance up to a ceiling. They
drive EM-MOR actuators at the 78 N·m effort and 56 V bus they trained with, on 0.65 restitution. A fall is contact with
anything other than a wheel, tilt past 60°, or a wheel 0.3 m below the floor it may run on (training's pit fall). The
crawl expert, which lies back to pass under a slab, is not offered yet.

```bash
./build/raiway_demo --headless gap 20 1.5   # task seconds [size m]: prints each goal and fall, then the count
```

## Browser page

Needs Emscripten **4.0.0** (the version the RaiSim WebAssembly SDK is built with):

```bash
git clone https://github.com/emscripten-core/emsdk.git && emsdk/emsdk install 4.0.0 && emsdk/emsdk activate 4.0.0
source emsdk/emsdk_env.sh
web/build_site.sh                    # downloads webassembly-sdk-2.19.0 into build-web/ unless RAISIM_WASM_SDK is set
python3 build-web/webassembly-sdk-2.19.0/share/rayrai/web/serve.py --directory build-web/site   # http://localhost:8000
```

Every push to `main` rebuilds the page and publishes it to GitHub Pages (`.github/workflows/pages.yml`, Pages source
"GitHub Actions"). The page needs cross-origin isolation, which the SDK's `isolation-worker.js` provides on GitHub
Pages.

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
./build/raiway_demo --headless stairs 1.0 0.0 10 1.0 0   # terrain vx wz seconds [level] [policy]: prints tracking
```

`web/serve_viewer.py` serves the browser viewer of raisim2Lib's `webassembly-<version>.zip` (unzipped next to this
repository) with the robot's files preloaded, so the meshes show; pages from `localhost` can reach a server.

## Policies

`rsc/raiway` is generated, do not edit it by hand:

```bash
cd ../raisimGymForSegway/raisimGymForSegway/sim2sim
python export_raisim2_demo.py -w <RUN>/full_XXX.pt [-l "label"] [--default]
```

It adds `policies/<name>/policy.txt` and its line in `policies.txt`, and writes the URDF, `raiway.rscene` and meshes.
`policy.txt` holds the observation normalizer, the actor (LeakyReLU, `action_bound` tanh) and the optional estimator.
Rebuild the page (or push) after an export.

The experts live in `experts/<task>/policy.txt` (format 2: the goal command inside the observation, the
estimator over six proprioceptive frames unless the actor was trained with `--no_est`, effort, actuator, material,
goal law and lie-back limits). Re-export one with the training conda env's python:

```bash
python tools/export_expert.py -w <RUN>/full_N.pt                         # a run of raiway_parkour_crawl (has git_info.txt)
python tools/export_expert.py -w <WARM>/full_N.pt --env_cfg <cfg.yaml>   # a checkpoint whose cfg predates the env, e.g. warm_gap
```

jumpup, gap and jumpdown are the `--no_est` runs (actor input 454) of `raiway_parkour_crawl` d76f541d; gap is an
intermediate checkpoint of a run still training. Swap in its final one with:

```bash
python tools/export_expert.py -w ../raisimGymForSegway/raisimGymForSegway/data/raiway_parkour_crawl/2026-12-05-09-08-14-6006-gap-no_est/full_18000.pt
```

The task comes from the run's cfg. `--env_cfg` names the training `cfg.yaml` (tasks block folded for the task) that
gives the time steps, actuator, materials and goal law. Then `[TASKS="jumpup gap jumpdown"] tools/parity.sh <training repo> <data dir> [env cfg] [python]` (the training repo at
the runs' commit, e.g. a worktree of d76f541d; the data dir holds the runs named on each file's `checkpoint` line, for
jumpup, gap and jumpdown `raisimGymForSegway/data/raiway_parkour_crawl`, for crawl its `archive_with_est`) rolls each exported expert out in the training env
through its python module, with every randomization and neighbouring level off. It replays the states through the
demo's controller and fails if the normalized observation, estimate (with an estimator) or action differ by more than
1e-3. It also prints how far the demo's own physics drifts from training's.

## Code

- `src/raiway_core.hpp` — terrains, the experts' obstacles, policy loading and the controller: the deployed part of
  `SegwayController.hpp` and `Environment.hpp` (observation, estimator history, PD at 2.5 ms substeps, resets,
  `cfg.yaml` material defaults, no randomization; for the experts the voxel scan, goal law, actuators and handover).
- `tools/` — the experts' export and the parity test against the training env.
- `src/raiway_web.cpp` — the browser page: Rayrai rendering, ImGui panel, keys.
- `src/raiway_demo.cpp` — the native server, remote keys and `--headless`.

Terrains use the `raiway_demo_mujoco` layouts on the 0.02 m training grid, with the boxes training buries in riser
faces and hurdles. On `STRAIGHT_STAIRS` at 0.3 m and 1.0 m/s the port matches the training environment to the second
decimal for three seconds; with a zero command these checkpoints creep backward at about 0.08 m/s, as in training.
