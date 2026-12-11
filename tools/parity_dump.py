"""Roll an end-to-end policy out in the training env (its python module and torch policy) and dump what the demo must reproduce.

    python tools/parity_dump.py --train <training repo> -w <RUN>/full_N.pt -o dump.txt

Every randomization is off, as in the demo, on one training terrain under a fixed velocity command. The dump holds the
env's height map around the rollout and, at random points between its nodes; per control step, the state the observation was taken in (gc, gv), the normalized
actor input (observation, command, estimate) and the action; build/raiway_parity replays the states through the demo's
controller over the same heights and compares.
"""
import argparse
import math
import os
import sys

import numpy as np
from ruamel.yaml import YAML, dump, RoundTripDumper

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--train", required=True, help="training repo root (built raisimGymForSegway/env/bin/raiway_controller module)")
parser.add_argument("-w", "--weight", required=True)
parser.add_argument("--terrain", default="HOLES", help="a training terrain whose map lies on 0.02 m nodes, which raiway_parity checks")
parser.add_argument("--level", type=float, default=0.2)
parser.add_argument("--vx", type=float, default=1.0)
parser.add_argument("--wz", type=float, default=0.3)
parser.add_argument("--seconds", type=float, default=4.0)
parser.add_argument("-o", "--out", required=True)
args = parser.parse_args()

train = os.path.realpath(args.train)
sys.path.insert(0, train)
from raisimGymForSegway.env.bin.raiway_controller import RaisimGymForSegway  # noqa: E402
from raisimGymForSegway.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv  # noqa: E402
import raisimGymForSegway.algo.ppo_est.module as ppo_module  # noqa: E402
from raisimGymForSegway.algo.ppo_est import mirror_grid  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
GRID = 0.02
run_dir, fname = os.path.split(os.path.realpath(args.weight))
iteration = fname.split("_", 1)[1].rsplit(".", 1)[0]
cfg = YAML().load(open(os.path.join(run_dir, "cfg.yaml")))
ecfg, arch = cfg["environment"], cfg["architecture"]
ecfg["num_envs"], ecfg["num_threads"], ecfg["render"], ecfg["test_mode"] = 1, 1, False, True
ecfg["curriculum"]["initial_factor"] = ecfg["curriculum"]["terrain_initial_factor"] = 1.0
ecfg["goal"]["prob"] = 0.0
ecfg["max_time"] = args.seconds + 10.0
ecfg["testmap"].update(load=True, use_level=True, level=args.level, type=args.terrain)
for key in ecfg["visualize"]:
    ecfg["visualize"][key] = False
for key, value in ecfg["randomization"].items():
    if isinstance(value, bool):
        ecfg["randomization"][key] = False

env = VecEnv(RaisimGymForSegway(train + "/rsc", dump(ecfg, Dumper=RoundTripDumper)), ecfg)
checkpoint = torch.load(args.weight, map_location="cpu", weights_only=False)
actor, est_dim = ppo_module.actor_from_state_dict(checkpoint["actor_architecture_state_dict"], env.num_obs, mirror_grid.GRID_AT, arch["mlp_shape"],
                                                  env.num_acts, "cpu", arch["action_bound"])
estimator = None
if est_dim:
    estimator = ppo_module.MLP_Estimator(env.num_est_input, arch["est_mlp_shape"], est_dim, "cpu")
    estimator.load_state_dict(checkpoint["estimator_architecture_state_dict"])
env.full_load_scaling(run_dir + "/", iteration)
env.load_est_scaling(run_dir + "/", iteration)
env.reset()
command = np.array([args.vx, 0.0, args.wz], dtype=np.float32)
gc, gv = np.zeros(env.num_gc, dtype=np.float32), np.zeros(env.num_gv, dtype=np.float32)
# the env's map on its own 0.02 m nodes, taken before the rollout since a finished episode regenerates it; as far as the command
# can drive plus the scan's reach
env.get_state(gc, gv)
reach = abs(args.vx) * args.seconds + 4.5
lo = np.floor((gc[:2] - reach) / GRID).astype(int)
hi = np.ceil((gc[:2] + reach) / GRID).astype(int)
xs, ys = GRID * np.arange(lo[0], hi[0] + 1), GRID * np.arange(lo[1], hi[1] + 1)
X, Y = np.meshgrid(xs, ys)
heights = env.get_terrain_height(X.ravel().astype(np.float32), Y.ravel().astype(np.float32)).astype(np.float64)
# heights between the nodes, by which raiway_parity tells whether these nodes are the env map's own
probe = np.random.default_rng(0).uniform([xs[1], ys[1]], [xs[-2], ys[-2]], size=(2000, 2)).astype(np.float32)
probe = np.column_stack((probe, env.get_terrain_height(probe[:, 0].copy(), probe[:, 1].copy()))).astype(np.float64)
steps = []
for _ in range(math.floor(args.seconds / ecfg["control_dt"])):
    env.set_command(command.copy())
    env.get_state(gc, gv)
    with torch.no_grad():
        obs, cmd, _, _, est_in, _ = env.observe_all(False, estimator is not None)
        a_in = torch.from_numpy(np.concatenate((obs, cmd), 1))
        if estimator is not None:
            a_in = torch.cat((a_in, estimator.forward(torch.from_numpy(est_in))), 1)
        action = actor.forward(a_in).numpy()
    steps.append(np.concatenate([gc, gv, a_in[0].numpy(), action[0]]).astype(np.float64))
    _, done = env.step(action)
    if done[0]:
        break
rows = np.array(steps)
with open(args.out, "w") as out:
    out.write("terrain %s %r\n" % (args.terrain, args.level))
    out.write("map %d %d %r %r\n" % (len(xs), len(ys), xs[0], ys[0]))
    out.write(" ".join("%.9g" % v for v in heights) + "\n")
    out.write("probes %d\n" % len(probe))
    out.write(" ".join("%.9g" % v for v in probe.ravel()) + "\n")
    out.write("steps %d %d\n" % rows.shape)
    for row in rows:
        out.write(" ".join("%.9g" % v for v in row) + "\n")
print("%s level %s at vx %s wz %s: %d steps, x %.2f -> %.2f m, dumped to %s" % (args.terrain, args.level, args.vx, args.wz, len(rows), rows[0, 0], rows[-1, 0], args.out))
