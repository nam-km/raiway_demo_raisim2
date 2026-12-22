# Raiway trail racing (UMV) demo on RaiSim2

One trail-racing policy of the Raiway wheel-legged robot, trained as in TENa
([arXiv:2611.15280](https://arxiv.org/abs/2611.15280)) by `raisimGymForSegway`, branch `raiway_umv` at commit `b7c58302`
(run `2026-12-21-07-24-07-5444-MLP`, `full_16000.pt`). Nobody commands it: it reads a height and label scan ahead
of it, races down the trail of a parkour track to the final zone and stands there. RaiSim2, the training environment's
own code and the policy (its deterministic mean action) run in WebAssembly on the page, nothing to install:

**<https://nam-km.github.io/raiway_demo_raisim2/umv/>** (recent Chrome or Edge; on Linux enable
`chrome://flags/#enable-unsafe-webgpu` and `#enable-vulkan`). The terrain page is at
<https://nam-km.github.io/raiway_demo_raisim2/>, the parkour experts at `/voxel_expert/` and the end-to-end parkour
policy at `/parkour_e2e/`.

Known limitation: this first UMV policy saturates its actions and arrives in an odd scissor pose; a retrained policy will
replace it (`tools/export_umv.py <checkpoint>` swaps it in).

## The page

- **Track**: the 17 parkour tracks of training (SLALOM, BOXES, RAMPS, PLATFORM, GAPS, STAIRS, CURBS, STONES, BUMPS,
  SLOPES, CIRCUIT, MIXED, BENDS, STEPS, ROUGH_HILL, STEPS_INCLINE, TERRACES), **Level** 0 to 9 (difficulty level/9),
  and a **regular** patch (unrandomized) or a **random** one drawn from the seed in the field, as training's evaluation
  builds them. A change rebuilds the patch when its widget is released; **R** or *Reset* restarts the episode on it.
- The terrain is painted with the training viewer's labels: yellow start, red trail, purple final zone, blue illegal,
  green off-trail, grey faces. *Height scan* shows the policy's 16 x 16 scan points, blue where they read trail.
- Status: elapsed time, the time the final zone was reached, the fail cause (joint limit, upper-body contact, illegal
  zone) and the episode length, the track's path at 1.5 m/s. An episode resets on its own 1.5 s after it ends.
- Real-time factor, joint velocities and torques over the last 5 s, and the requested PD torque against the EM-MOR
  operating region the actuators clip to.

## How it stays the training environment

`tools/export_umv.py` copies the run's own `Environment.hpp`, `SegwayController.hpp` and `RandomHeightMapGenerator.hpp`
(saved in the run folder when training started) into `src/training/`, next to the training's `Yaml.cpp`, and writes the
run's `cfg.yaml` and the actor (535 → 512 → 512 → 512 → 6, ELU) with its observation normalizer into `rsc/raiway/policy`.
`src/raiway_core.hpp` builds `raisim::ENVIRONMENT` itself in test mode (no noise or randomization, mid-range friction,
restitution and joint losses, 56 V EM-MOR actuators), so the observation, PD control, actuators, terrain, labels and
fail checks are the training code, not a port. The demo only adds the normalization and the actor.

## Parity with training

`tools/parity.sh` rolls an episode out in the training environment (`tools/parity_dump.py`, Python, raisim 2.23) and
again in the demo (`build/raiway_parity`, native), first replaying the training's actions, then closed loop on the
demo's own. Six tracks (STAIRS 3, GAPS 2, STONES 3, TERRACES 6, BOXES 4, SLALOM 3) on their regular patch and the
random patch of seed 7, 196 to 2260 steps each:

| | max \|demo − training\| |
|---|---|
| observation (joint state, twist, gravity, scan heights, last action) | 5e-9 (the dump's precision) |
| scan labels, stand flag | 0 |
| action | 4.2e-5 against the float32 torch actor, 5e-8 against a float64 one |
| base position / quaternion | 1e-6 m / 3e-8 |
| final zone time, end step and cause | identical |

Closed loop against the float64 actor the demo stays at those numbers through every episode. Against the float32 actor
it cannot: rounding the actor in float32 alone changes how 6 of the 12 episodes end (STONES 3 regular fails at an
illegal zone after 420 steps in float32 and reaches the final zone at 8.19 s in float64), so training's own episodes are
not reproducible to that precision either.

The page is a browser build of the same code but not bit-identical: training compiles with `-march=native`, whose fused
multiply-adds decide which grid vertices a primitive's edge covers, so `raiway_parity` does too. WebAssembly has no
such contraction; built without it, 33 of 68 regular patches (17 tracks × levels 0, 3, 6, 9) differ in a vertex by
over 1 mm or in a label (up to 2 m where a stair or slope edge moves by a cell), random ones only on BENDS (2 cm). On STAIRS 3 the
page reaches the final zone at 10.91 s, training's float32 episode at 10.98 s.

## Build

Browser page, with Emscripten **4.0.0** (the version the RaiSim WebAssembly SDK is built with):

```bash
git clone https://github.com/emscripten-core/emsdk.git && emsdk/emsdk install 4.0.0 && emsdk/emsdk activate 4.0.0
source emsdk/emsdk_env.sh
web/build_site.sh                    # downloads webassembly-sdk-2.23.0 into build-web/ unless RAISIM_WASM_SDK is set
python3 build-web/webassembly-sdk-2.23.0/share/rayrai/web/serve.py --directory build-web/site   # http://localhost:8000
```

The `main` branch's Pages workflow builds this branch into `/umv/`. A push here starts that workflow
(`.github/workflows/redeploy.yml`), so the page follows this branch a few minutes later.

Native, with raisim2Lib next to this directory (or `-DRAISIM2LIB_DIR`), a C++20 compiler, CMake 3.18 and the RaiSim
activation file in `~/.raisim`:

```bash
cmake -S . -B build && cmake --build build -j8
./build/raiway_demo                  # the environment's RaisimServer on port 8080, for rayrai_tcp_viewer; sliders pick the patch
./build/raiway_demo --headless STAIRS 3 [seed]   # one episode, prints how it ended
./build/raiway_core_test             # tracks and levels, spawn on START, seeded patches, episode end and hold, actuators
tools/parity.sh <training repo> <data dir holding the run> [python] --track STAIRS --level 3 [--random --seed 7] [--float64]
```

The native server has no browser viewer or keyboard control: the robot drives itself.

## Code

- `src/raiway_core.hpp`: the policy file, the environment in test mode, patches, episodes and the motor region.
- `src/raiway_web.cpp`: the browser page (Rayrai rendering, labelled terrain, ImGui panel).
- `src/raiway_demo.cpp`: the native server and `--headless`.
- `src/training/`: generated by `tools/export_umv.py`, do not edit.
- `tools/`: the export, the core test and the parity check.

## License

The RaiSim WebAssembly SDK's license (`build-web/site/raisim-license.txt`) lets academic users distribute programs built
with it, for academic purposes only, and requires the notice the page shows; the SDK itself is never committed or
published.
