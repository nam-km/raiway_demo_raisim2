"""Export a UMV (trail racing) checkpoint for the demo: python tools/export_umv.py <RUN>/full_N.pt [-l "label"]

Writes rsc/raiway/policy/{policy.txt, policy.bin, cfg.yaml} and copies the run's own Environment.hpp, SegwayController.hpp
and RandomHeightMapGenerator.hpp (saved in the run folder when it started) into src/training/envs/raiway_controller, so
the demo builds the exact environment code the policy was trained with. Rebuild the page after an export.
"""
import argparse
import os
import re
import shutil

import numpy as np
import torch
from ruamel.yaml import YAML, RoundTripDumper, dump

ENV_SOURCES = ("Environment.hpp", "SegwayController.hpp", "RandomHeightMapGenerator.hpp")
VERSION = 6

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("checkpoint", help="<run>/full_N.pt of raisimGymForSegway's raiway_umv")
parser.add_argument("-l", "--label", default=None, help="the name the page shows; defaults to the run and iteration")
args = parser.parse_args()

repo = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
checkpoint = os.path.realpath(args.checkpoint)
run_dir, fname = os.path.split(checkpoint)
run = os.path.basename(run_dir)
match = re.fullmatch(r"full_(\d+)\.pt", fname)
if not match:
    raise SystemExit("%s: expected a full_<iteration>.pt checkpoint" % checkpoint)
iteration = int(match.group(1))
for name in ENV_SOURCES + ("cfg.yaml", "ppo.py", "mean%d.csv" % iteration, "var%d.csv" % iteration):
    if not os.path.isfile(os.path.join(run_dir, name)):
        raise SystemExit("%s has no %s, which the export needs" % (run_dir, name))

with open(os.path.join(run_dir, "ppo.py")) as f:
    ppo_source = f.read()
# the demo's action is tanh(action_unit * mlp(obs)), linear layers with ELU between them, as ppo.py's ActorCritic computes it
if ("nn.ELU()" not in ppo_source or "return self.actor(obs) * self.action_unit" not in ppo_source
        or "def act_inference(self, obs):\n        return torch.tanh(self.mean(obs))" not in ppo_source):
    raise SystemExit("%s/ppo.py does not compute the action as tanh(action_unit * mlp(obs)) with ELU layers; update the demo's Policy first" % run_dir)

cfg = YAML().load(open(os.path.join(run_dir, "cfg.yaml")))
hidden = list(cfg["architecture"]["hidden"])
state = torch.load(checkpoint, map_location="cpu", weights_only=False)["policy_state_dict"]
layers = []
k = 0
while "actor.%d.weight" % k in state:
    layers.append((state["actor.%d.weight" % k].numpy().astype(np.float32), state["actor.%d.bias" % k].numpy().astype(np.float32)))
    k += 2
widths = [layers[0][0].shape[1]] + [w.shape[0] for w, _ in layers]
if "tanh_squashed" not in state or not bool(state["tanh_squashed"]):
    raise SystemExit("%s is not a tanh-squashed policy, the only kind the demo runs" % checkpoint)
action_unit = state["action_unit"].numpy().astype(np.float32)
if action_unit.shape != (widths[-1],):
    raise SystemExit("the action unit has %s entries, the actor acts on %d" % (action_unit.shape, widths[-1]))
if widths[1:-1] != hidden:
    raise SystemExit("the actor's hidden widths %s disagree with cfg.yaml's architecture.hidden %s" % (widths[1:-1], hidden))
mean = np.loadtxt(os.path.join(run_dir, "mean%d.csv" % iteration), dtype=np.float32)
var = np.loadtxt(os.path.join(run_dir, "var%d.csv" % iteration), dtype=np.float32)
if mean.shape != (widths[0],) or var.shape != (widths[0],):
    raise SystemExit("the observation statistics have %s entries, the actor reads %d" % (mean.shape, widths[0]))

out = os.path.join(repo, "rsc", "raiway", "policy")
os.makedirs(out, exist_ok=True)
# float32 little-endian: the normalizer's mean and variance, per layer its weight (row-major, out x in) and bias, then the action unit
with open(os.path.join(out, "policy.bin"), "wb") as f:
    for array in [mean, var] + [a for layer in layers for a in layer] + [action_unit]:
        f.write(np.ascontiguousarray(array, dtype="<f4").tobytes())
label = args.label or "%s, iteration %d" % (run, iteration)
with open(os.path.join(out, "policy.txt"), "w") as f:
    f.write("raiway_policy %d\n" % VERSION)
    f.write("checkpoint %s/%s\n" % (run, fname))
    f.write("label %s\n" % label)
    f.write("layers %d %s\n" % (len(layers), " ".join(str(w) for w in widths)))
# the environment's Yaml.cpp reads a list only when its items are indented under their key, as the runner hands it the cfg
with open(os.path.join(out, "cfg.yaml"), "w") as f:
    f.write(dump(cfg, Dumper=RoundTripDumper, block_seq_indent=2))
sources = os.path.join(repo, "src", "training", "envs", "raiway_controller")
os.makedirs(sources, exist_ok=True)
for name in ENV_SOURCES:
    shutil.copyfile(os.path.join(run_dir, name), os.path.join(sources, name))
print("exported %s (%s) to %s, with its environment sources in %s" % (checkpoint, " -> ".join(str(w) for w in widths), out, sources))
