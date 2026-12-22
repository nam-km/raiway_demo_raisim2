# Raiway end-to-end parkour demo on RaiSim2

One end-to-end policy of the Raiway wheel-legged robot (`raisimGymForSegway`, branch `raiway_parkour_e2e`) driven by
your velocity command over a mixed course: a box, a gap, stairs up and down, curbs, stepping stones, a rough patch and
a slope. It runs on RaiSim2 itself, with the training physics, contacts, actuators and height map, in two forms built
from the same controller code:

- **Browser page** — RaiSim and the policy compiled to WebAssembly, nothing to install:
  <https://nam-km.github.io/raiway_demo_raisim2/parkour_e2e/> (recent Chrome or Edge; on Linux enable
  `chrome://flags/#enable-unsafe-webgpu` and `#enable-vulkan`). The `main` branch's terrain page is at
  <https://nam-km.github.io/raiway_demo_raisim2/> and the `voxel_expert` branch's parkour experts at `/voxel_expert/`.
- **Native server** — a `RaisimServer` program viewed with `rayrai_tcp_viewer` or the RaiSim browser viewer.

## The course and its controls

| Stretch | Size the panel sets | Training's range (terrain level 0 to 1) |
|---|---|---|
| BOXES | box height | 0.2 to 1.0 m |
| GAPS | gap width (the pit deepens with it, to 1 m) | 0.4 to 4.0 m |
| STAIRS UP | riser height of 5 steps | 0.02 to 0.40 m |
| STAIRS DOWN | riser height, back down to the ground in the fewest risers no higher, on treads that keep the flight at 35° or under | 0.02 to 0.40 m |
| TUK | height of 3 curbs | 0.02 to 0.40 m |
| HOLES | stone height (the holes deepen and the stones roll with it) | 0.05 to 0.30 m |
| HEIGHT_MAP | fixed at level 1 | 0.7 m peak to peak |
| SLOPE | fixed at level 1 | 35° to 1 m |

The page starts with every size at its largest, level 1 of its terrain, which is past what a policy clears on some
stretches; lower a slider or pick the stretch to start at. A size slider rebuilds the course when released.

The arrow keys (or W/A/S/D) are a joystick with two positions: held, ↑/↓ command the *Forward speed vx* forward or backward
(default 2.0 m/s, backward at most 2 m/s) and ←/→ the *Yaw rate wz* (default 1.0 rad/s); released, the command is
zero. R resets. Raise *Forward speed vx* for the gap: at level 1 training commands about 2 m/s at the box and 4.4 m/s at the
gap, and no faster than 1.5 m/s on the stairs, curbs and stones. A fall (a contact other than wheels and shanks, tilt past 60°, or a wheel in the gap's pit) resets after a
second, leaving the map at once. Orange spheres are the actor's scans (a body grid of 4 lines from 1 m behind the base to 4 m ahead, and a line per tire),
hidden until *Height scan* is ticked. The page also shows the command, the measured body velocity, the real-time
factor, the joints' velocity and torque over the last 5 s, and the requested PD torque against the motor operating
region (EM-MOR) the policy's actuators clip to.

## Browser page

Needs Emscripten **4.0.0** (the version the RaiSim WebAssembly SDK is built with):

```bash
git clone https://github.com/emscripten-core/emsdk.git && emsdk/emsdk install 4.0.0 && emsdk/emsdk activate 4.0.0
source emsdk/emsdk_env.sh
web/build_site.sh                    # downloads webassembly-sdk-2.21.0 into build-web/ unless RAISIM_WASM_SDK is set
python3 build-web/webassembly-sdk-2.21.0/share/rayrai/web/serve.py --directory build-web/site   # http://localhost:8000
```

The `main` branch's Pages workflow builds this branch into `/parkour_e2e/`. A push here starts that workflow
(`.github/workflows/redeploy.yml`), so the page follows this branch a few minutes later.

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
./build/raiway_demo --headless 10 2.0 0 0 0.6   # seconds vx wz [start stretch] [size per obstacle ...]: prints falls and progress
```

## Policies

`rsc/raiway/policies` is generated, do not edit it by hand:

```bash
python tools/export_e2e.py -w <RUN>/full_XXX.pt [-l "label"] [--default]
```

It writes `policies/<run>_<iteration>/policy.txt` and its line in `policies.txt`: the observation normalizer, the
frozen scan encoder (the VAE's posterior mean over the body grid), the actor that reads its latent, the actuators, the
ground friction, restitution and joint losses at the middle of the ranges training draws them from, and the `track`
block that sizes the box and the gap. Rebuild the page after an export.

The page runs `33_vae16_4m_overtable_progress_boxcorner45_seed3_50k/full_50000.pt`: commanded 2.5 m/s it crosses a 2.56 m
gap that the earlier 20000-iteration policies fell into, since it is trained to find the take-off speed under a command
down to a third of it. A policy of the earlier grid, 53 points a line to 3 m ahead, is refused.

## Checks

```bash
./build/raiway_core_test                                   # the course's sizes, the spawn, the actuators' region, the pit fall
tools/parity.sh <training repo> <data dir holding the runs> [python] [--terrain GAPS --level 0.3 --vx 2.5 --wz 0]
```

`tools/parity.sh` rolls the default policy out in the training environment with every randomization off, replays the
states through the demo's controller over the environment's own height map and compares the normalized actor input and
the action step by step (they agree to 1e-4 on HOLES, HEIGHT_MAP and GAPS). It refuses a terrain whose map is not
built on 0.02 m nodes, such as the stairs, since the replayed map would misplace every riser.

## Code

- `src/raiway_core.hpp` — the course, policy loading and the controller: the deployed part of `SegwayController.hpp`
  and `Environment.hpp` (observation, scan encoder, PD at 2.5 ms substeps through the EM-MOR actuators, joint losses,
  resets, no randomization).
- `src/raiway_web.cpp` — the browser page: Rayrai rendering, ImGui panel, keys.
- `src/raiway_demo.cpp` — the native server, remote keys and `--headless`.
