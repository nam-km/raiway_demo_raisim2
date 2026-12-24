# Raiway trail racing (UMV) demo on RaiSim2

One trail-racing policy of the Raiway wheel-legged robot, trained as in TENa
([arXiv:2611.15280](https://arxiv.org/abs/2611.15280)) by `raisimGymForSegway`, branch `raiway_umv` at commit `3dd3ab18`
with working-tree changes not committed there yet (run `2026-12-24-04-51-57-5491-MLP`; the policy is the weight average
of its `full_30000.pt` to `full_32000.pt`, folder `best_avg5_5491_30000-32000`). Nobody commands it: it reads a height
and label scan around and ahead of it, races down the trail of a parkour track to the final zone and stands there.
RaiSim2, the training environment's own code and the policy (its deterministic mean action) run in WebAssembly on the
page, nothing to install:

**<https://nam-km.github.io/raiway_demo_raisim2/umv/>** (recent Chrome or Edge; on Linux enable
`chrome://flags/#enable-unsafe-webgpu` and `#enable-vulkan`). The terrain page is at
<https://nam-km.github.io/raiway_demo_raisim2/>, the parkour experts at `/voxel_expert/` and the end-to-end parkour
policy at `/parkour_e2e/`.

This policy was trained to lift its wheels over stair and curb edges instead of striking them: scan rows from 0.2 m
behind the base, 0.1 m apart up to 0.7 m ahead and sparser out to 2.8 m, 2 cm of scan height noise, a penalty on a
wheel's contact up the front of its rim, and a tyre restitution of 0.45 to 0.75 (0.6 here). On 21 random patches it
strikes none of the 0.10 m risers (STAIRS level 8) and 2 % of the 0.15 m ones (level 12).

Known limitations: 0.19 m risers (STAIRS level 16) are still struck about one time in four and climbed on 13 of 21
random patches, and RAMPS from level 12 ends in the illegal zone 2.9 s into the episode, as it does for the five policies
compared so far. `tools/export_umv.py <checkpoint>` swaps another policy in.

## The page

- **Track**: the 17 parkour tracks of training (SLALOM, BOXES, RAMPS, PLATFORM, GAPS, STAIRS, CURBS, STONES, BUMPS,
  SLOPES, CIRCUIT, MIXED, BENDS, STEPS, ROUGH_HILL, STEPS_INCLINE, TERRACES), **Level** 0 to 36 (difficulty level/36),
  and a **regular** patch (unrandomized) or a **random** one drawn from the seed in the field, as training's evaluation
  builds them. A change rebuilds the patch when its widget is released; **R** or *Reset* restarts the episode on it.
- The terrain is painted with the training viewer's labels: yellow start, red trail, purple final zone, blue illegal,
  green off-trail, grey faces. *Height scan* shows the policy's 16 x 16 scan points, blue where they read trail.
- Status: elapsed time, the time the final zone was reached, the fail cause (joint limit, upper-body contact, illegal
  zone) and the episode length, the track's path at the cfg's pace of 0.75 m/s. An episode ends 2 s after the final
  zone is reached, as in training, and resets on its own 1.5 s after it ends.
- Real-time factor, joint velocities and torques over the last 5 s, and the requested PD torque against the EM-MOR
  operating region the actuators clip to.

## How it stays the training environment

`tools/export_umv.py` copies the run's own `Environment.hpp`, `SegwayController.hpp` and `RandomHeightMapGenerator.hpp`
(saved in the run folder when training started) into `src/training/`, next to the training's `Yaml.cpp`, and writes the
run's `cfg.yaml` and the actor (535 → 512 → 512 → 512 → 6, ELU; the action is tanh of its output times the policy's
action unit) with its observation normalizer into `rsc/raiway/policy`. A weight-averaged policy is exported the same
way from a folder holding the averaged `full_N.pt`, its normalizer files and the run's sources.
`src/raiway_core.hpp` builds `raisim::ENVIRONMENT` itself in test mode (no noise or randomization, mid-range friction,
restitution and joint losses, 56 V EM-MOR actuators), so the observation, PD control, actuators, terrain, labels and
fail checks are the training code, not a port. The demo only adds the normalization and the actor.

## Parity with training

`tools/parity.sh` rolls an episode out in the training environment (`tools/parity_dump.py`, Python, raisim 2.23) and
again in the demo (`build/raiway_parity`, native), first replaying the training's actions, then closed loop on the
demo's own. Six tracks (STAIRS 12, GAPS 8, STONES 12, TERRACES 24, BOXES 16, SLALOM 12) on their regular patch and the
random patch of seed 7, 732 to 1558 steps each:

| | max \|demo − training\| |
|---|---|
| observation (joint state, twist, gravity, scan heights, last action) | 5e-8 (the dump's precision) |
| scan labels, stand flag | 0 |
| action | 1.9e-6 against the float32 torch actor, 5e-10 against a float64 one |
| base position / quaternion | 1e-6 m / 3e-8 |
| final zone time, end step and cause | identical |

Closed loop against the float64 actor the demo stays at those numbers through every episode. Against the float32 actor
it cannot: rounding the actor in float32 alone shifts the arrival in the final zone by up to 0.05 s in 9 of the 12
episodes (all 12 arrive either way), so training's own episodes are not reproducible to that precision either.

The page is a browser build of the same code but not bit-identical: training compiles with `-march=native`, whose fused
multiply-adds decide which grid vertices a primitive's edge covers, so `raiway_parity` does too. WebAssembly has no
such contraction, so a patch on the page can differ from training's in a vertex or a label where a stair or slope
edge moves by a cell (measured with the previous policy's terrain code: 33 of 68 regular patches by over 1 mm or a
label, random ones only on BENDS), and its episodes differ from training's by a fraction of a second.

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
./build/raiway_demo --headless STAIRS 12 [seed]  # one episode, prints how it ended
./build/raiway_core_test             # tracks and levels, spawn on START, seeded patches, episode end and hold, actuators
tools/parity.sh <training repo> <data dir holding the run> [python] --track STAIRS --level 12 [--random --seed 7] [--float64]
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
