"""Roll the UMV policy out in the training env (its python module and torch policy) and dump what the demo must reproduce.

    python tools/parity_dump.py --train <training repo> -w <RUN>/full_N.pt --track STAIRS --level 12 [--random --seed 7] -o dump.txt

The env runs in test mode, as the demo does, on the patch the training tester builds after setSeed(seed): one episode of
the policy's mean action until it fails or times out. Per control step the dump holds the state the observation was
taken in (gc, gv), the normalized observation, the action and the episode info (time, on trail, in the final zone,
reached it, fail cause); build/raiway_parity runs the same episode in the demo and compares.
"""
import argparse
import os
import sys

import numpy as np
from ruamel.yaml import YAML, dump, RoundTripDumper

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--train", required=True, help="training repo root, its raisimGymForSegway/env/bin/raiway_controller module built")
parser.add_argument("-w", "--weight", required=True)
parser.add_argument("--track", required=True, help="a parkour track, e.g. STAIRS or PARKOUR_STAIRS")
parser.add_argument("--level", type=int, required=True)
parser.add_argument("--random", action="store_true", help="a random patch, drawn after setSeed(seed); otherwise the regular one")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--steps", type=int, default=3000, help="at most this many control steps")
parser.add_argument("--float64", action="store_true",
                    help="run the actor in float64 as the demo does, so a closed loop can be followed past the float32 rounding the episode amplifies")
parser.add_argument("-o", "--out", required=True)
args = parser.parse_args()

train = os.path.realpath(args.train)
# nothing may resolve to another checkout's module
sys.path = [p for p in sys.path if not os.path.isdir(os.path.join(p, "raisimGymForSegway"))]
sys.path.insert(0, train)
from raisimGymForSegway.env.bin.raiway_controller import RaisimGymForSegway  # noqa: E402
import raisimGymForSegway.env.bin.raiway_controller as module  # noqa: E402
from raisimGymForSegway.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv  # noqa: E402
from raisimGymForSegway.algo.ppo import ppo as PPO  # noqa: E402
import torch  # noqa: E402

assert os.path.realpath(module.__file__).startswith(train), module.__file__
torch.set_num_threads(1)
run_dir, fname = os.path.split(os.path.realpath(args.weight))
iteration = int(fname.split("_", 1)[1].rsplit(".", 1)[0])
cfg = YAML().load(open(os.path.join(run_dir, "cfg.yaml")))
ecfg = cfg["environment"]
ecfg.update(num_envs=1, num_threads=1, render=False, test_mode=True)
ecfg["visualize"]["scan"] = False
env = VecEnv(RaisimGymForSegway(train + "/rsc", dump(ecfg, Dumper=RoundTripDumper, block_seq_indent=2)), ecfg)
state = torch.load(args.weight, map_location="cpu", weights_only=False)["policy_state_dict"]
policy = PPO.ActorCritic(env.num_obs, env.num_value_obs, env.num_acts, cfg["architecture"]["hidden"], state["action_unit"])
policy.load_state_dict(state)
policy.eval()
if args.float64:
    policy.double()
env.load_scaling(run_dir, iteration)

track = args.track if args.track.startswith("PARKOUR_") else "PARKOUR_" + args.track
levels = ecfg["curriculum"]["levels"]
env.wrapper.setSeed(args.seed)
env.set_test_terrain(track, args.level / (levels - 1), args.random)
env.reset()
env.get_terrain_statistics()
extent = env.get_terrain_extent()

gc, gv = np.zeros(env.num_gc, dtype=np.float32), np.zeros(env.num_gv, dtype=np.float32)
rows, failed, timeout = [], False, False
for _ in range(args.steps):
    obs, _ = env.observe(False)
    with torch.no_grad():
        action = policy.act_inference(torch.from_numpy(obs).to(torch.float64 if args.float64 else torch.float32)).numpy()
    env.get_state(gc, gv)
    info = env.get_episode_info()[0].copy()
    rows.append(np.concatenate([gc, gv, obs[0], action[0].astype(np.float32), info]).astype(np.float64))
    _, done, timed_out = env.step(action.astype(np.float32))
    if done[0]:
        failed, timeout = not timed_out[0], bool(timed_out[0])
        break
stats = env.get_terrain_statistics()[track]
success = bool(stats["successes"] > 0)
cause = next((k for k in ("fail_contact", "fail_joint", "fail_illegal") if stats[k] > 0), "none")

rows = np.array(rows)
with open(args.out, "w") as out:
    out.write("patch %s %d %d %d %s\n" % (track, args.level, int(args.random), args.seed, "float64" if args.float64 else "float32"))
    out.write("extent %s\n" % " ".join("%.17g" % v for v in extent))
    out.write("end %d %d %d %d %s\n" % (len(rows), int(failed), int(timeout), int(success), cause))
    out.write("steps %d %d\n" % rows.shape)
    for row in rows:
        out.write(" ".join("%.9g" % v for v in row) + "\n")
reached = rows[rows[:, -2] > 0, -5]
print("%s level %d %s: %d steps, %s, final zone %s, dumped to %s" % (
    track, args.level, "random seed %d" % args.seed if args.random else "regular", len(rows),
    "failed (%s)" % cause if failed else "timed out" if timeout else "still running",
    "reached at %.2f s" % reached[0] if len(reached) else "not reached", args.out))
