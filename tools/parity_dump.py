"""Roll an expert out in the training env (its python module and torch policy) and dump what the demo must reproduce.

    python tools/parity_dump.py --train <training repo> -w <RUN>/full_N.pt [--env_cfg <cfg.yaml>] -o dump.txt

Every randomization is off, as in the demo, and no neighbouring level is drawn, so the course is the test obstacle alone.
Each control step writes the state the observation was taken in (gc, gv), the normalized observation, the estimator's
output (none for an actor trained with --no_est) and the action; build/raiway_parity replays the states through the
demo's controller and compares.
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
parser.add_argument("--env_cfg", help="cfg.yaml of the env the expert runs in; defaults to the run's")
parser.add_argument("--difficulty", type=float, default=0.3)
parser.add_argument("--distance", type=float, default=1.5, help="axle to the near edge at the spawn [m]")
parser.add_argument("--speed", type=float, default=0.0, help="spawn speed [m/s]")
parser.add_argument("--seconds", type=float, default=4.0)
parser.add_argument("--pitch", type=float, help="spawn at rest with the base pitched back this many degrees (and yawed 0.3 rad), through training's relay spawn")
parser.add_argument("-o", "--out", required=True)
args = parser.parse_args()

train = os.path.realpath(args.train)
sys.path.insert(0, train)
from raisimGymForSegway.env.bin.raiway_controller import RaisimGymForSegway  # noqa: E402
from raisimGymForSegway.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv  # noqa: E402
import raisimGymForSegway.algo.ppo_est.module as ppo_module  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from export_expert import fold_task  # noqa: E402

torch.set_num_threads(1)
run_dir, fname = os.path.split(os.path.realpath(args.weight))
iteration = fname.split("_", 1)[1].rsplit(".", 1)[0]
run_cfg = YAML().load(open(os.path.join(run_dir, "cfg.yaml")))
task = run_cfg["environment"]["task"]
ecfg = fold_task(YAML().load(open(args.env_cfg)), task) if args.env_cfg else run_cfg["environment"]
ecfg["num_envs"], ecfg["num_threads"], ecfg["render"], ecfg["test_mode"] = 1, 1, False, True
ecfg["curriculum"]["initial_factor"] = 1.0
ecfg["course"]["neighbour_prob"] = 0.0
for key in ecfg["randomization"]:
    if isinstance(ecfg["randomization"][key], bool):
        ecfg["randomization"][key] = False

env = VecEnv(RaisimGymForSegway(train + "/rsc", dump(ecfg, Dumper=RoundTripDumper)), ecfg)
arch = run_cfg["architecture"]
checkpoint = torch.load(args.weight, map_location="cpu", weights_only=False)
est_dim = ppo_module.actor_est_dim(checkpoint["actor_architecture_state_dict"], env.num_obs, 0, env.num_est)
actor = ppo_module.MLP_ActorEst(env.num_obs, arch["mlp_shape"], env.num_acts, est_dim, "cpu", arch["action_bound"], 0)
actor.load_state_dict(checkpoint["actor_architecture_state_dict"])
if est_dim:
    estimator = ppo_module.MLP_Estimator(env.num_est_input, arch["est_mlp_shape"], est_dim, "cpu")
    estimator.load_state_dict(checkpoint["estimator_architecture_state_dict"])
env.load_scaling(run_dir, iteration)
if est_dim:
    env.load_est_scaling(run_dir, iteration)

if args.pitch is not None:
    # a relay snapshot [gc, gv, wheel clearance, 1], placed by the env on its floor; a drawn speed (< 0) lets the tester reuse it
    half_pitch, half_yaw = -0.5 * math.radians(args.pitch), 0.15
    quat = [math.cos(half_yaw) * math.cos(half_pitch), -math.sin(half_yaw) * math.sin(half_pitch),
            math.cos(half_yaw) * math.sin(half_pitch), math.sin(half_yaw) * math.cos(half_pitch)]
    snapshot = np.zeros(env.num_gc + env.num_gv + 2, dtype=np.float32)
    snapshot[3:7], snapshot[7:13], snapshot[-1] = quat, [0.8, -1.6, 0.0, 0.8, -1.6, 0.0], 1.0
    ecfg["spawn"]["reuse_prob"] = 1.0
    env = VecEnv(RaisimGymForSegway(train + "/rsc", dump(ecfg, Dumper=RoundTripDumper)), ecfg)
    env.load_scaling(run_dir, iteration)
    if est_dim:
        env.load_est_scaling(run_dir, iteration)
    env.add_relay_snapshots(snapshot[None])
    args.speed = -1.0
env.set_test_course(0, args.difficulty, args.distance, args.speed)
env.reset()
tags = env.logging_tags
gc, gv = np.zeros(env.num_gc, dtype=np.float32), np.zeros(env.num_gv, dtype=np.float32)
log0 = dict(zip(tags, env.get_logging_info()))
report0 = env.get_jump_reports()[0]
course = ecfg["course"]
slab_top = course["slab_top"] if task == "crawl" else 0.0
steps = []
for _ in range(math.floor(args.seconds / ecfg["control_dt"])):
    env.get_state(gc, gv)
    obs = env.observe(False).copy()
    with torch.no_grad():
        est = estimator.forward(torch.from_numpy(env.get_est_input()).unsqueeze(0)) if est_dim else torch.zeros(1, 1, 0)
        action = actor.forward(torch.cat((torch.from_numpy(obs).unsqueeze(0), est), dim=2)).squeeze(0).numpy()
    steps.append(np.concatenate([gc, gv, obs[0], est.squeeze(0)[0].numpy(), action[0]]).astype(np.float64))
    _, done = env.step_no_reset(action)
    if done[0]:
        break
final = env.get_jump_reports()[0]
report = dict(zip(["difficulty", "width", "height", "far_z"], final[:4]))
with open(args.out, "w") as out:
    out.write("task %s\n" % task)
    # near-edge offset of the spawn's axle midpoint; the demo finds the edge from the same axle
    out.write("course %r %r %r %r %r %r %r\n" % (float(log0["x_near"]), float(log0["width"]), float(log0["height"]), float(log0["far_z"]),
                                                  float(report0[-1]), slab_top, -course["pit_depth"]))
    # the axle midpoint's offset from the goal at the spawn, and the speed cap
    out.write("goal %r %r %r\n" % (float(report0[21]), float(report0[22]), ecfg["goal"]["test_speed"]))
    out.write("steps %d %d\n" % (len(steps), steps[0].size))
    for row in steps:
        out.write(" ".join("%.9g" % v for v in row) + "\n")
print("%s: %d steps, %s, crossed %s, dumped to %s" % (task, len(steps), {k: round(float(v), 3) for k, v in report.items()},
                                                     bool(final[9]), args.out))
